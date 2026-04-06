"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         Adversarial IoT Intrusion Detection System — Full Pipeline v2       ║
║                                                                              ║
║  Flow ครบทุก Block ตาม Diagram:                                              ║
║  [Input] → [Preprocessing] → [Primary LightGBM Model]                      ║
║         → [Threat Model Graybox: GSGA Hybrid Attack]                        ║
║         → [Auxiliary IF Model] → [Hybrid Fusion] → [Decision Loop]         ║
║         → [GSGA Ensemble Output] → [Final Output]                           ║
║                                                                              ║
║  CHANGES v2:                                                                 ║
║  1. RF → LightGBM (Primary Model) — เร็วกว่า 5–10x, แม่นขึ้น              ║
║  2. sklearn GBM Oracle → LightGBM Oracle — เร็วกว่า 10–20x                ║
║  3. GSGO + GA → GSGA Hybrid Attack (ไม่แข่งกัน ทำงานร่วมกัน)              ║
║     GSGO: global search → ส่ง top solutions ให้ GA                          ║
║     GA:   local refinement → ปรับละเอียดต่อจาก GSGO                        ║
║     Per-sample selection → Ensemble Pool → Replay Buffer                    ║
║  4. ลบ Unnamed:0 (data leakage fix)                                         ║
║  5. IF score normalize ก่อน Fusion (scale fix)                              ║
║  6. SHAP feature importance (explainability)                                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

ใช้งาน:
    python check_new.py                   # ใช้ไฟล์ 3333.csv (default)
    python check_new.py --csv myfile.csv  # ระบุไฟล์เอง
    python check_new.py --generate        # สร้าง 3333.csv ใหม่แล้วรัน
"""

import argparse
import sys
import os
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wilcoxon
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_recall_curve,
    auc as sk_auc,
)

# LightGBM — แทน RandomForest และ GradientBoosting
try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
    print("[WARNING] lightgbm ไม่ได้ติดตั้ง — ติดตั้งด้วย: pip install lightgbm")
    print("[WARNING] fallback ไปใช้ RandomForest + GradientBoosting แทน")
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# SHAP — explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# PyTorch — DL Feature Selection (Attention Autoencoder)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARNING] torch ไม่ได้ติดตั้ง — DL Feature Selection จะถูกข้ามไป")
    print("[WARNING] ติดตั้งด้วย: pip install torch")

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# BANNER
# ══════════════════════════════════════════════════════════════════════════════

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║    Adversarial IoT IDS — Gray-box Hardening Pipeline v2      ║
║    LightGBM + Isolation Forest + GSGA Hybrid Attack          ║
╚══════════════════════════════════════════════════════════════╝
"""


def section(title: str):
    print(f"\n{'═'*62}")
    print(f"  {title}")
    print(f"{'═'*62}")


def log(tag: str, msg: str):
    print(f"  [{tag}] {msg}")


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    # ── CSV / Data ──────────────────────────────────────────────────────────
    csv_path: str = "3333.csv"
    label_column: str = "label"
    test_size: float = 0.30
    random_state: int = 42

    # ── Primary Model (LightGBM — แทน Random Forest) ────────────────────────
    lgbm_n_estimators: int = 300
    lgbm_max_depth: int = 8
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_min_child_samples: int = 20
    # fallback RF params (ถ้า LightGBM ไม่ได้ติดตั้ง)
    rf_n_estimators: int = 200
    rf_max_depth: int = 12
    rf_min_samples_leaf: int = 5

    # ── Auxiliary Model (Isolation Forest) ──────────────────────────────────
    if_n_estimators: int = 150
    if_contamination: float = 0.10

    # ── Hybrid Fusion ────────────────────────────────────────────────────────
    rf_weight: float = 0.60
    if_weight: float = 0.40
    fusion_threshold: float = 0.50

    # ── GSGA Hybrid Attack (GSGO → GA pipeline) ──────────────────────────────
    # Round 1: GSGO global search
    gsgo_population: int = 40
    gsgo_iterations: int = 30
    gsgo_top_k: int = 10            # top-k solutions ส่งให้ GA
    # Round 2: GA local refinement
    ga_population: int = 40
    ga_generations: int = 25
    ga_mutation_rate: float = 0.12
    # Adaptive ε
    base_epsilon: float = 0.08

    # ── Decision Loop (Iterative Hardening) ──────────────────────────────────
    max_iterations: int = 3
    asr_convergence_delta: float = 0.01
    anomaly_stop_threshold: float = -0.35

    # ── Early-Exit Fast Path ─────────────────────────────────────────────────
    early_exit_confidence: float = 0.97

    # ── Replay Buffer + Online Retraining ────────────────────────────────────
    replay_buffer_size: int = 600
    online_retrain_every: int = 100

    # ── Confidence Routing (LightGBM Oracle) ────────────────────────────────
    routing_low: float = 0.38
    routing_high: float = 0.62

    # ── Drift Detection ──────────────────────────────────────────────────────
    drift_pvalue: float = 0.05

    # ── DL Feature Selection (Attention Autoencoder) ─────────────────────────
    dl_feature_selection: bool = True      # เปิด/ปิด DL feature selection
    dl_top_k_features: int = 5             # เลือก top-k features ที่สำคัญที่สุด
    dl_bottleneck_dim: int = 4             # ขนาด bottleneck ของ Autoencoder
    dl_epochs: int = 80                    # จำนวน epoch training
    dl_lr: float = 1e-3                    # learning rate
    dl_batch_size: int = 2048              # batch size (ใหญ่ได้เพราะ dataset ใหญ่)
    dl_max_samples: int = 50000            # จำกัด samples สำหรับ train AE (เพื่อความเร็ว)


CFG = Config()


# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 1 — GENERATE / LOAD CSV (Raw Network Traffic: PCAP → CSV)
# ══════════════════════════════════════════════════════════════════════════════

def generate_iot_csv(path: str = "3333.csv", n_samples: int = 3000):
    """
    จำลองข้อมูล IoT-23 / Bot-IoT style flow features แล้วบันทึกเป็น CSV
    (เหมือน pcap → scapy → LIST/DICT → pandas → CSV)
    """
    section("GENERATE SYNTHETIC IoT-23 DATASET → 3333.csv")

    np.random.seed(42)
    n_benign = int(n_samples * 0.70)
    n_attack = n_samples - n_benign

    feat = [
        "duration", "proto", "src_port", "dst_port",
        "src_bytes", "dst_bytes", "missed_bytes",
        "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes",
        "dns_query_len", "http_req_len", "http_resp_len", "ssl_cert_len",
        "flow_pkts_per_sec", "flow_bytes_per_sec",
        "pkt_len_mean", "pkt_len_std", "iat_mean",
    ]

    benign = np.column_stack([
        np.random.exponential(5, n_benign),
        np.random.choice([6, 17], n_benign),
        np.random.randint(1024, 65535, n_benign),
        np.random.choice([80, 443, 53, 22, 8080], n_benign),
        np.random.exponential(500, n_benign),
        np.random.exponential(1200, n_benign),
        np.random.poisson(2, n_benign),
        np.random.randint(1, 20, n_benign),
        np.random.exponential(600, n_benign),
        np.random.randint(1, 30, n_benign),
        np.random.exponential(1400, n_benign),
        np.random.randint(5, 50, n_benign),
        np.random.randint(50, 500, n_benign),
        np.random.randint(100, 2000, n_benign),
        np.random.randint(100, 1000, n_benign),
        np.random.exponential(10, n_benign),
        np.random.exponential(2000, n_benign),
        np.random.exponential(500, n_benign),
        np.random.exponential(200, n_benign),
        np.random.exponential(0.1, n_benign),
    ])

    attack = np.column_stack([
        np.random.exponential(0.5, n_attack),
        np.random.choice([6, 17, 1], n_attack),
        np.random.randint(1024, 65535, n_attack),
        np.random.choice([23, 2323, 80, 7547, 8080], n_attack),
        np.random.exponential(5000, n_attack),
        np.random.exponential(100, n_attack),
        np.random.poisson(50, n_attack),
        np.random.randint(100, 5000, n_attack),
        np.random.exponential(6000, n_attack),
        np.random.randint(0, 5, n_attack),
        np.random.exponential(200, n_attack),
        np.random.randint(0, 10, n_attack),
        np.random.randint(500, 5000, n_attack),
        np.random.randint(0, 200, n_attack),
        np.random.randint(0, 100, n_attack),
        np.random.exponential(500, n_attack),
        np.random.exponential(80000, n_attack),
        np.random.exponential(1200, n_attack),
        np.random.exponential(800, n_attack),
        np.random.exponential(0.001, n_attack),
    ])

    X = np.vstack([benign, attack])
    y = np.array([0] * n_benign + [1] * n_attack)

    df = pd.DataFrame(X, columns=feat)
    df["label"] = y
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(path, index=False)

    log("CSV", f"บันทึกไฟล์ → {path}  shape={df.shape}")
    log("CSV", f"Benign={n_benign}  Attack={n_attack}  Features={len(feat)}")
    return df



# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 1b — PCAP LOADER (pcap → scapy → flow features → DataFrame)
# ══════════════════════════════════════════════════════════════════════════════

class PcapLoader:
    """
    แปลง .pcap → flow-level features → pandas DataFrame
    ที่ตรงกับ Zeek/IoT-23 format เพื่อส่งเข้า DataPreprocessor ได้เลย

    Flow key = (src_ip, dst_ip, src_port, dst_port, proto)
    Features ที่คำนวณ:
        duration, proto, src_port, dst_port,
        orig_bytes (src_bytes), resp_bytes,
        missed_bytes, orig_pkts, orig_ip_bytes,
        resp_pkts, resp_ip_bytes,
        flow_pkts_per_sec, flow_bytes_per_sec,
        pkt_len_mean, pkt_len_std, iat_mean
    """

    # map proto number → ชื่อ
    PROTO_NUM = {6: "tcp", 17: "udp", 1: "icmp", 58: "icmpv6"}

    def load(self, pcap_path: str, label: int = -1,
             max_packets: int = 0) -> pd.DataFrame:
        """
        อ่าน pcap แล้วคืน DataFrame

        Parameters
        ----------
        pcap_path : str   — path ไฟล์ .pcap / .pcapng
        label     : int   — 0=benign, 1=attack, -1=ไม่ระบุ (ไม่มี column label)
        max_packets: int  — จำกัดจำนวน packet (0 = ไม่จำกัด)
        """
        section("BLOCK 1b — PCAP LOADER")
        if not os.path.exists(pcap_path):
            raise FileNotFoundError(f"ไม่พบไฟล์ pcap: '{pcap_path}'")

        try:
            from scapy.all import rdpcap, IP, TCP, UDP, ICMP
        except ImportError:
            raise ImportError(
                "ต้องติดตั้ง scapy ก่อน:\n"
                "  pip install scapy\n"
                "หรือใช้ CSV แทน: --csv your_file.csv"
            )

        log("PCAP", f"กำลังอ่าน: {pcap_path}")
        t0 = time.time()
        packets = rdpcap(pcap_path)
        if max_packets > 0:
            packets = packets[:max_packets]
        log("PCAP", f"อ่านได้ {len(packets)} packets  ({time.time()-t0:.2f}s)")

        # ── Aggregate packets → flows ──────────────────────────────────────
        # flow_data[flow_key] = dict of lists
        flows: Dict = {}

        for pkt in packets:
            if IP not in pkt:
                continue

            ip = pkt[IP]
            proto_num = ip.proto

            # src/dst port
            if TCP in pkt:
                sport, dport = pkt[TCP].sport, pkt[TCP].dport
            elif UDP in pkt:
                sport, dport = pkt[UDP].sport, pkt[UDP].dport
            else:
                sport, dport = 0, 0

            # flow key (bidirectional: เรียง tuple ให้ src < dst)
            fwd_key = (ip.src, ip.dst, sport, dport, proto_num)
            rev_key = (ip.dst, ip.src, dport, sport, proto_num)

            # ตรวจว่าเป็น flow ที่มีแล้วหรือยัง
            if fwd_key in flows:
                key = fwd_key
                direction = "orig"
            elif rev_key in flows:
                key = rev_key
                direction = "resp"
            else:
                # flow ใหม่
                key = fwd_key
                direction = "orig"
                flows[key] = {
                    "ts_first": float(pkt.time),
                    "ts_last":  float(pkt.time),
                    "orig_bytes": 0, "resp_bytes": 0,
                    "orig_pkts":  0, "resp_pkts":  0,
                    "orig_ip_bytes": 0, "resp_ip_bytes": 0,
                    "missed_bytes": 0,
                    "pkt_lens": [],
                    "iats": [],
                    "last_ts": float(pkt.time),
                }

            f = flows[key]
            pkt_len = len(pkt)
            ip_len  = len(ip)
            ts      = float(pkt.time)

            # IAT (inter-arrival time)
            iat = ts - f["last_ts"]
            if iat > 0:
                f["iats"].append(iat)
            f["last_ts"] = ts
            f["ts_last"]  = max(f["ts_last"], ts)
            f["ts_first"] = min(f["ts_first"], ts)
            f["pkt_lens"].append(pkt_len)

            payload = len(ip.payload) if hasattr(ip, "payload") else 0

            if direction == "orig":
                f["orig_bytes"]    += payload
                f["orig_pkts"]     += 1
                f["orig_ip_bytes"] += ip_len
            else:
                f["resp_bytes"]    += payload
                f["resp_pkts"]     += 1
                f["resp_ip_bytes"] += ip_len

        log("PCAP", f"รวม {len(flows)} flows จาก {len(packets)} packets")

        # ── แปลง flows dict → DataFrame ───────────────────────────────────
        records = []
        for (src_ip, dst_ip, sport, dport, proto_num), f in flows.items():
            duration = max(f["ts_last"] - f["ts_first"], 1e-6)
            total_pkts  = f["orig_pkts"] + f["resp_pkts"]
            total_bytes = f["orig_bytes"] + f["resp_bytes"]

            pkt_lens = f["pkt_lens"] if f["pkt_lens"] else [0]
            iats     = f["iats"]     if f["iats"]     else [0]

            rec = {
                "duration":          round(duration, 6),
                "proto":             self.PROTO_NUM.get(proto_num, str(proto_num)),
                "src_port":          sport,
                "dst_port":          dport,
                "orig_bytes":        f["orig_bytes"],
                "resp_bytes":        f["resp_bytes"],
                "missed_bytes":      f["missed_bytes"],
                "orig_pkts":         f["orig_pkts"],
                "orig_ip_bytes":     f["orig_ip_bytes"],
                "resp_pkts":         f["resp_pkts"],
                "resp_ip_bytes":     f["resp_ip_bytes"],
                "flow_pkts_per_sec": round(total_pkts  / duration, 4),
                "flow_bytes_per_sec":round(total_bytes / duration, 4),
                "pkt_len_mean":      round(float(np.mean(pkt_lens)), 4),
                "pkt_len_std":       round(float(np.std(pkt_lens)), 4),
                "iat_mean":          round(float(np.mean(iats)), 6),
            }
            if label >= 0:
                rec["label"] = label
            records.append(rec)

        df = pd.DataFrame(records)
        log("PCAP", f"DataFrame shape: {df.shape}")
        log("PCAP", f"Columns: {list(df.columns)}")

        if label >= 0:
            log("PCAP", f"Label={label} ({'Attack' if label==1 else 'Benign'}) "
                        f"บน {len(df)} flows")
        else:
            log("PCAP", "ไม่มี label — ระบุด้วย --pcap-label 0 หรือ 1")

        return df

    def load_multiple(self, pcap_paths_labels: List[Tuple[str, int]]) -> pd.DataFrame:
        """
        โหลดหลาย pcap พร้อมกัน เช่น:
          loader.load_multiple([
              ("benign.pcap", 0),
              ("attack.pcap", 1),
          ])
        """
        dfs = []
        for path, lbl in pcap_paths_labels:
            df = self.load(path, label=lbl)
            dfs.append(df)
        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
        log("PCAP", f"รวม {len(pcap_paths_labels)} ไฟล์ → {combined.shape[0]} flows total  "
                    f"(Benign={int((combined['label']==0).sum())}  "
                    f"Attack={int((combined['label']==1).sum())})")
        return combined

    @staticmethod
    def save_to_csv(df: pd.DataFrame, out_path: str):
        """บันทึก flow features เป็น CSV เพื่อใช้ซ้ำได้โดยไม่ต้องแปลง pcap ใหม่"""
        df.to_csv(out_path, index=False)
        log("PCAP", f"บันทึก flow CSV → {out_path}  ({len(df)} rows)")


# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 2b — DL FEATURE SELECTION (Attention Autoencoder)
#
#  ทำงานหลัง Preprocessing (normalize แล้ว) ก่อนส่งเข้า LightGBM
#  Autoencoder : บีบ feature ผ่าน bottleneck → feature ที่ reconstruct ได้ดี = สำคัญ
#  Attention   : เรียนรู้ weight ต่อ feature อัตโนมัติ → weight สูง = สำคัญ
#  รวมสองคะแนน → เลือก top-k features
# ══════════════════════════════════════════════════════════════════════════════

if TORCH_AVAILABLE:
    class _AttentionAutoencoderNet(nn.Module):
        """
        Neural Network: Attention + Autoencoder รวมกัน
        Input  → Attention (weight per feature)
               → Weighted Input
               → Encoder (compress)
               → Bottleneck
               → Decoder (reconstruct)
               → Output
        """
        def __init__(self, input_dim: int, bottleneck_dim: int):
            super().__init__()
            hidden = max(16, input_dim * 4)

            # Attention branch: เรียนรู้ weight ต่อ feature
            self.attention = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, input_dim),
                nn.Softmax(dim=1),          # weight รวม = 1 ต่อ sample
            )

            # Encoder: บีบ feature
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden, bottleneck_dim),
                nn.ReLU(),
            )

            # Decoder: reconstruct กลับ
            self.decoder = nn.Sequential(
                nn.Linear(bottleneck_dim, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Linear(hidden, input_dim),
                nn.Sigmoid(),               # output [0,1] ตรงกับ normalized input
            )

        def forward(self, x):
            attn_weights = self.attention(x)        # (batch, input_dim)
            x_weighted   = x * attn_weights         # element-wise weight
            encoded      = self.encoder(x_weighted)
            decoded      = self.decoder(encoded)
            return decoded, attn_weights

        def get_feature_scores(self, X_tensor: "torch.Tensor"):
            """
            คำนวณ importance score ต่อ feature
            score = 0.5 × attention_score + 0.5 × (1/reconstruction_error)
            """
            self.eval()
            with torch.no_grad():
                decoded, attn = self.forward(X_tensor)

                # Reconstruction error ต่อ feature (ต่ำ = reconstruct ได้ดี = สำคัญ)
                recon_err   = torch.mean((X_tensor - decoded) ** 2, dim=0)
                recon_score = 1.0 / (recon_err + 1e-8)
                recon_norm  = recon_score / (recon_score.sum() + 1e-8)

                # Attention score ต่อ feature (mean across samples)
                attn_score = torch.mean(attn, dim=0)
                attn_norm  = attn_score / (attn_score.sum() + 1e-8)

                # รวมสองคะแนน equally weighted
                final_score = 0.5 * recon_norm + 0.5 * attn_norm

            return final_score.cpu().numpy()


class DLFeatureSelector:
    """
    DL-based Feature Selection using Attention Autoencoder
    เรียกหลัง DataPreprocessor.fit_transform() เสร็จแล้ว
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._selected_idx: Optional[List[int]] = None
        self._feature_scores: Optional[List] = None
        self._available = TORCH_AVAILABLE and cfg.dl_feature_selection

    def fit_select(
        self,
        X_train: np.ndarray,
        feature_names: List[str],
    ) -> Tuple[List[int], List[Tuple[str, float]]]:
        """
        เทรน Attention Autoencoder แล้วเลือก top-k features
        Returns:
            selected_idx   : list of column indices ที่ถูกเลือก
            ranked_features: list of (name, score) เรียงจากมากไปน้อย
        """
        section("BLOCK 2b — DL FEATURE SELECTION (Attention Autoencoder)")

        if not self._available:
            log("DL-FS", "PyTorch ไม่พร้อม หรือ dl_feature_selection=False → ข้ามขั้นตอนนี้")
            self._selected_idx = list(range(len(feature_names)))
            self._feature_scores = [(n, 1.0) for n in feature_names]
            return self._selected_idx, self._feature_scores

        import torch

        # ── จำกัด samples เพื่อความเร็ว ────────────────────────────────
        n_samples = min(len(X_train), self.cfg.dl_max_samples)
        idx_sample = np.random.RandomState(42).choice(
            len(X_train), n_samples, replace=False
        )
        X_sub = X_train[idx_sample].astype(np.float32)
        X_tensor = torch.FloatTensor(X_sub)

        input_dim = X_train.shape[1]
        bottleneck = min(self.cfg.dl_bottleneck_dim, max(2, input_dim - 1))

        log("DL-FS", f"Training Attention Autoencoder  "
                     f"input={input_dim} → bottleneck={bottleneck}  "
                     f"samples={n_samples}  epochs={self.cfg.dl_epochs}")

        model = _AttentionAutoencoderNet(input_dim, bottleneck)
        optimizer = optim.Adam(model.parameters(), lr=self.cfg.dl_lr,
                               weight_decay=1e-5)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

        # ── Training Loop ─────────────────────────────────────────────
        t0 = time.time()
        model.train()
        batch_size = self.cfg.dl_batch_size
        best_loss = float('inf')

        for epoch in range(self.cfg.dl_epochs):
            epoch_loss = 0.0
            perm = torch.randperm(len(X_tensor))
            n_batches = 0

            for i in range(0, len(X_tensor), batch_size):
                batch = X_tensor[perm[i:i + batch_size]]
                optimizer.zero_grad()
                decoded, _ = model(batch)
                loss = criterion(decoded, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            epoch_loss /= max(n_batches, 1)
            scheduler.step()

            if epoch_loss < best_loss:
                best_loss = epoch_loss

            if (epoch + 1) % 20 == 0:
                log("DL-FS", f"Epoch {epoch+1:3d}/{self.cfg.dl_epochs}  "
                             f"loss={epoch_loss:.6f}  best={best_loss:.6f}")

        log("DL-FS", f"Training complete  ({time.time()-t0:.2f}s)  best_loss={best_loss:.6f}")

        # ── Compute Feature Scores ─────────────────────────────────────
        scores = model.get_feature_scores(X_tensor)
        ranked = sorted(
            zip(feature_names, scores.tolist()),
            key=lambda x: x[1], reverse=True
        )

        # ── แสดงผล ───────────────────────────────────────────────────
        print(f"\n{'─'*62}")
        print("  DL FEATURE IMPORTANCE (Attention + Reconstruction Score)")
        print(f"{'─'*62}")
        total_score = sum(s for _, s in ranked)
        for name, score in ranked:
            pct = (score / total_score * 100) if total_score > 0 else 0
            bar_len = int(pct / 2)
            bar = "█" * bar_len
            bar_empty = "░" * (50 - bar_len)
            marker = " ✓" if name in [n for n, _ in ranked[:self.cfg.dl_top_k_features]] else "  "
            print(f"  {name:25s} {pct:5.1f}%{marker}  [{bar}{bar_empty}]")

        top_k = min(self.cfg.dl_top_k_features, len(feature_names))
        selected_names = [n for n, _ in ranked[:top_k]]
        selected_idx   = [feature_names.index(n) for n in selected_names]

        print(f"\n  [DL-FS] Selected top-{top_k} features: {selected_names}")
        print(f"  [DL-FS] Dropped : {[n for n in feature_names if n not in selected_names]}")

        self._selected_idx   = selected_idx
        self._feature_scores = ranked
        return selected_idx, ranked

    def transform(self, X: np.ndarray) -> np.ndarray:
        """ตัด X ให้เหลือแค่ features ที่เลือกไว้"""
        if self._selected_idx is None:
            return X
        return X[:, self._selected_idx]

    @property
    def selected_idx(self) -> Optional[List[int]]:
        return self._selected_idx




class DataPreprocessor:
    """
    pcap → scapy → python LIST/DICT → pandas
    data clean: remove noise, normalization, feature sanity, split test/train
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.scaler = MinMaxScaler()
        self.feature_names: List[str] = []
        self._baseline: Optional[np.ndarray] = None

    # ── โหลด CSV ──────────────────────────────────────────────────────────
    def load_csv(self, path: str) -> pd.DataFrame:
        section("BLOCK 1-2 — LOAD CSV & DATA PREPROCESSING")
        if not os.path.exists(path):
            raise FileNotFoundError(f"ไม่พบไฟล์ '{path}' — ใช้ --generate เพื่อสร้างไฟล์จำลอง")

        df = pd.read_csv(path , index_col=0)
        log("LOAD", f"อ่านไฟล์สำเร็จ: {path}  shape={df.shape}")
        log("LOAD", f"Columns: {list(df.columns)}")

        # ตรวจ label column
        if self.cfg.label_column not in df.columns:
            raise ValueError(
                f"ไม่พบ column '{self.cfg.label_column}' ใน CSV\n"
                f"  Columns ที่มี: {list(df.columns)}\n"
                f"  แก้ไข: ระบุ label_column ใน Config ให้ตรง"
            )
        return df

    # ── Preprocessing ─────────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:

        # ── ทิ้ง columns ที่ไม่ใช้ใน Zeek/IoT-23 ───────────────────────
        DROP_ALWAYS = ['ts', 'uid', 'id.orig_h', 'id.resp_h',
                       'tunnel_parents', 'local_orig', 'local_resp', 'history','Unnamed: 0']
        dropped = [c for c in DROP_ALWAYS if c in df.columns]
        if dropped:
            df = df.drop(columns=dropped)
            log("PREPROC", f"Drop Zeek metadata columns: {dropped}")

        # ── แทนค่า '-' (Zeek missing value) ด้วย 0 ──────────────────────
        df = df.replace('-', 0).replace('', 0)

        # ── Encode categorical columns ────────────────────────────────────
        PROTO_MAP = {'tcp': 6, 'udp': 17, 'icmp': 1, 'icmpv6': 58}
        SERVICE_MAP = {
            'http': 0, 'dns': 1, 'ssl': 2, 'ssh': 3, 'dhcp': 4,
            'ftp': 5, 'smtp': 6, 'irc': 7, 'ntp': 8, 'snmp': 9,
            '-': 10, 0: 10
        }
        CONN_MAP = {
            'SF': 0, 'S0': 1, 'REJ': 2, 'RSTO': 3, 'RSTR': 4,
            'S1': 5, 'S2': 6, 'S3': 7, 'RSTOS0': 8, 'RSTRH': 9,
            'SH': 10, 'SHR': 11, 'OTH': 12, 0: 12
        }
        if 'proto'      in df.columns:
            df['proto']      = df['proto'].map(PROTO_MAP).fillna(0)
        if 'service'    in df.columns:
            df['service']    = df['service'].map(SERVICE_MAP).fillna(10)
        if 'conn_state' in df.columns:
            df['conn_state'] = df['conn_state'].map(CONN_MAP).fillna(12)

        label_col = self.cfg.label_column

        # ── เลือก feature columns ────────────────────────────────────────
        feat_cols = [c for c in df.columns if c != label_col]

        # แปลงทุก feature column เป็น numeric (string ที่เหลือ → NaN)
        for col in feat_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # ทิ้ง columns ที่ยังเป็น string ล้วน (แปลงไม่ได้เลย)
        non_numeric = [c for c in feat_cols if df[c].isnull().all()]
        if non_numeric:
            log("PREPROC", f"ทิ้ง non-numeric columns: {non_numeric}")
            df = df.drop(columns=non_numeric)
            feat_cols = [c for c in feat_cols if c not in non_numeric]

        self.feature_names = feat_cols
        log("PREPROC", f"Features ที่ใช้ ({len(feat_cols)}): {feat_cols}")

        X = df[feat_cols].values.astype(np.float64)

        # ── แปลง label → 0/1 (รองรับทุกรูปแบบ) ─────────────────────────
        BENIGN_VALS = {'benign', '0', 'normal', 'legitimate'}
        raw_label = df[label_col]
        unique_labels = raw_label.unique().tolist()
        # แปลงเป็น string ก่อนเสมอ แล้วค่อย map
        y = raw_label.apply(
            lambda x: 0 if str(x).strip().lower() in BENIGN_VALS else 1
        ).values.astype(int)
        log("PREPROC", f"Label encode: {unique_labels[:8]} -> 0=Benign, 1=Attack")
        log("PREPROC", f"Label distribution: Benign={int((y==0).sum())}  Attack={int((y==1).sum())}")

        # 1) Fill NaN ก่อนทุกอย่าง — ทำ 3 ชั้นเพื่อให้ไม่มี NaN หลงเหลือ
        nan_count_before = int(np.isnan(X).sum())
        if nan_count_before > 0:
            # ชั้น 1: fill ด้วย column mean
            col_means = np.nanmean(X, axis=0)
            # ชั้น 2: ถ้า column ทั้งหมดเป็น NaN → mean จะเป็น nan ด้วย → ใช้ 0 แทน
            col_means = np.where(np.isnan(col_means), 0.0, col_means)
            inds = np.where(np.isnan(X))
            X[inds] = np.take(col_means, inds[1])
            # ชั้น 3: ตรวจอีกรอบ ถ้ายังมี → fill 0
            still_nan = np.isnan(X).sum()
            if still_nan > 0:
                X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            log("PREPROC", f"Fill NaN: {nan_count_before} cells → filled  "
                           f"(remaining={int(np.isnan(X).sum())}) ✓")
        else:
            log("PREPROC", "Fill NaN: ไม่พบ NaN ✓")

        # ตรวจ Inf ด้วย
        inf_count = int(np.isinf(X).sum())
        if inf_count > 0:
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            log("PREPROC", f"Replace Inf: {inf_count} cells → 0 ✓")

        # 2) Remove noise: clip extreme outliers (1st–99th percentile)
        lo = np.nanpercentile(X, 1, axis=0)
        hi = np.nanpercentile(X, 99, axis=0)
        # ป้องกัน lo == hi (zero-range column)
        lo = np.where(np.isnan(lo), 0.0, lo)
        hi = np.where(np.isnan(hi), 1.0, hi)
        X = np.clip(X, lo, hi)
        log("PREPROC", "Clip outliers (1st–99th percentile) ✓")

        # 3) Normalization: MinMaxScaler → [0, 1]
        X = self.scaler.fit_transform(X)
        # final NaN guard หลัง scaler (กรณี lo==hi ทำให้ scale หาร 0)
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)
        log("PREPROC", "MinMaxScaler normalization [0,1] ✓")

        # 4) Feature sanity: ตรวจ zero-variance features
        var = X.var(axis=0)
        zero_var = np.where(var < 1e-8)[0]
        if len(zero_var) > 0:
            log("PREPROC", f"Zero-variance features (ตัดออก): {[self.feature_names[i] for i in zero_var]}")
            keep = [i for i in range(X.shape[1]) if i not in zero_var]
            X = X[:, keep]
            self.feature_names = [self.feature_names[i] for i in keep]

        # 4b) DL Feature Selection — Attention Autoencoder
        #     ทำหลัง normalize และ zero-variance filter เสร็จแล้ว
        #     เก็บ selector ไว้ใน self เพื่อใช้ transform X_test ทีหลัง
        self.dl_selector = DLFeatureSelector(self.cfg)
        if self.cfg.dl_feature_selection and TORCH_AVAILABLE:
            selected_idx, _ = self.dl_selector.fit_select(X, self.feature_names)
            X = X[:, selected_idx]
            self.feature_names = [self.feature_names[i] for i in selected_idx]
            log("PREPROC", f"DL Feature Selection ✓  final features ({len(self.feature_names)}): {self.feature_names}")
        else:
            self.dl_selector._selected_idx = list(range(len(self.feature_names)))

        # 5) Final assertion — ต้องไม่มี NaN/Inf ก่อนส่งออก
        assert not np.isnan(X).any(), "PREPROC ERROR: ยังมี NaN ใน X หลัง preprocessing"
        assert not np.isinf(X).any(), "PREPROC ERROR: ยังมี Inf ใน X หลัง preprocessing"

        self._baseline = X.copy()
        log("PREPROC", f"Feature sanity check ✓  final shape: {X.shape}  NaN=0  Inf=0")

        # 5) Split
        return X, y

    def split(self, X: np.ndarray, y: np.ndarray):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.cfg.test_size,
            stratify=y,
            random_state=self.cfg.random_state,
        )
        log("SPLIT", f"Train={len(X_train)}  Test={len(X_test)}  "
                     f"(Attack_train={y_train.sum()}  Attack_test={y_test.sum()})")
        return X_train, X_test, y_train, y_test

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = self.scaler.transform(X)
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)
        # Apply DL feature selection (ถ้ามี)
        if hasattr(self, 'dl_selector') and self.dl_selector._selected_idx is not None:
            X = self.dl_selector.transform(X)
        return X

    # ── NEW: Feature Drift Detector (KS-test) ─────────────────────────────
    def detect_drift(self, X_new: np.ndarray) -> Dict:
        if self._baseline is None:
            return {"drift_detected": False, "drifted_features": [], "drift_ratio": 0.0}

        drifted = []
        for i, fname in enumerate(self.feature_names):
            stat, p = ks_2samp(self._baseline[:, i], X_new[:, i])
            if p < self.cfg.drift_pvalue:
                drifted.append({"feature": fname, "ks_stat": round(float(stat), 4),
                                "p_value": round(float(p), 6)})

        return {
            "drift_detected": len(drifted) > 0,
            "drifted_features": drifted,
            "drift_ratio": len(drifted) / max(len(self.feature_names), 1),
        }


# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 3 — PRIMARY DETECTION MODEL (LightGBM — แทน Random Forest)
# ══════════════════════════════════════════════════════════════════════════════

class PrimaryDetectionModel:
    """
    LightGBM — Supervised Detection (แทน Random Forest)
    เร็วกว่า RF 5–10x บน large tabular dataset
    มี built-in feature importance และรองรับ SHAP
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._use_lgbm = LGBM_AVAILABLE

        if self._use_lgbm:
            self.model = lgb.LGBMClassifier(
                n_estimators=cfg.lgbm_n_estimators,
                max_depth=cfg.lgbm_max_depth,
                learning_rate=cfg.lgbm_learning_rate,
                num_leaves=cfg.lgbm_num_leaves,
                min_child_samples=cfg.lgbm_min_child_samples,
                class_weight="balanced",
                n_jobs=1,
                random_state=cfg.random_state,
                verbose=-1,
            )
        else:
            # fallback: RandomForest ถ้าไม่มี LightGBM
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(
                n_estimators=cfg.rf_n_estimators,
                max_depth=cfg.rf_max_depth,
                min_samples_leaf=cfg.rf_min_samples_leaf,
                class_weight="balanced",
                n_jobs=1,
                random_state=cfg.random_state,
            )
        self.trained = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        model_name = "LightGBM" if self._use_lgbm else "RandomForest (fallback)"
        section(f"BLOCK 3 — PRIMARY DETECTION MODEL ({model_name})")
        t0 = time.time()
        self.model.fit(X_train, y_train)
        self.trained = True
        if self._use_lgbm:
            log("LGBM", f"Training complete  ({time.time()-t0:.2f}s)  "
                        f"n_estimators={self.cfg.lgbm_n_estimators}  "
                        f"max_depth={self.cfg.lgbm_max_depth}  "
                        f"learning_rate={self.cfg.lgbm_learning_rate}")
        else:
            log("RF", f"Training complete  ({time.time()-t0:.2f}s)  "
                      f"n_estimators={self.cfg.rf_n_estimators}  max_depth={self.cfg.rf_max_depth}")

    def _get_attack_proba(self, X: np.ndarray) -> np.ndarray:
        """ดึง probability class=1"""
        proba_all = self.model.predict_proba(X)
        classes = list(self.model.classes_)
        if 1 in classes:
            return proba_all[:, classes.index(1)]
        else:
            return np.zeros(len(X))

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        proba = self._get_attack_proba(X)
        labels = (proba >= 0.5).astype(int)
        return labels, proba

    def decision_feedback(self, X: np.ndarray) -> np.ndarray:
        return self._get_attack_proba(X)

    def feature_importance(self, feature_names: List[str], top_n: int = 10) -> pd.DataFrame:
        imp = self.model.feature_importances_
        df = pd.DataFrame({"feature": feature_names, "importance": imp})
        return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    def shap_importance(self, X_sample: np.ndarray, feature_names: List[str]) -> Optional[pd.DataFrame]:
        """SHAP feature importance — explainability เพิ่มเติม"""
        if not SHAP_AVAILABLE:
            return None
        try:
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X_sample)
            if isinstance(shap_values, list):
                # binary classification: class 1
                sv = np.abs(shap_values[1]).mean(axis=0)
            else:
                sv = np.abs(shap_values).mean(axis=0)
            df = pd.DataFrame({"feature": feature_names, "shap_importance": sv})
            return df.sort_values("shap_importance", ascending=False).reset_index(drop=True)
        except Exception as e:
            log("SHAP", f"SHAP failed: {e}")
            return None


# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 4 — GSGA HYBRID ADVERSARIAL ATTACK
#           (Gray-box Swarm-Genetic Adversarial Attack)
#
#  เดิม: GSGO และ GA รันแยก แข่งกัน เลือกอันเดียว
#  ใหม่: GSGO → GA pipeline (ทำงานร่วมกัน)
#    Round 1: GSGO global search → หา promising regions → top-k solutions
#    Round 2: GA local refinement → รับ GSGO solutions เป็น initial pop → ปรับละเอียด
#    Pool: รวม GSGO + GA ทุก sample → per-sample เลือกดีที่สุด → Replay Buffer
# ══════════════════════════════════════════════════════════════════════════════

class GrayBoxThreatModel:
    """
    GSGA Hybrid Attack — Gray-box Swarm-Genetic Adversarial Attack
    ไม่แข่งกัน แต่ทำงานต่อเนื่องกัน:
      GSGO: global search (swarm) → หา region ที่ evade ได้
      GA:   local refinement → ปรับ GSGO solutions ให้ L2 ต่ำและ ASR สูงขึ้น
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg

    # ── Adaptive Perturbation Budget ε ────────────────────────────────────
    def _adaptive_epsilon(self, anomaly_scores: np.ndarray) -> np.ndarray:
        norm = (anomaly_scores - anomaly_scores.min()) / (np.ptp(anomaly_scores) + 1e-8)
        factor = 1 / (1 + np.exp(-(norm - 0.5) * 4))
        return self.cfg.base_epsilon * (0.5 + 0.5 * factor)

    @staticmethod
    def _apply_constraints(X_adv: np.ndarray) -> np.ndarray:
        return np.clip(X_adv, 0.0, 1.0)

    # ─────────────────────────────────────────────────────────────────────
    # Round 1: GSGO — Global Search
    # หา promising regions → คืน top-k solutions ต่อ sample
    # ─────────────────────────────────────────────────────────────────────
    def _gsgo_global_search(
        self,
        X: np.ndarray,
        primary_model: PrimaryDetectionModel,
        anomaly_scores: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        GSGO global search
        Returns:
            X_adv_gsgo  : best solution ต่อ sample (n, d)
            top_k_pool  : top-k solutions ต่อ sample สำหรับส่งให้ GA (n, top_k, d)
        """
        n, d = X.shape
        k = self.cfg.gsgo_top_k
        epsilons = self._adaptive_epsilon(anomaly_scores)
        X_adv_gsgo = X.copy()
        top_k_pool = np.zeros((n, k, d))

        for i in range(n):
            eps = float(epsilons[i])
            x_i = X[i].copy()

            pop = x_i + np.random.uniform(-eps, eps, (self.cfg.gsgo_population, d))
            pop = self._apply_constraints(pop)

            best_x = x_i.copy()
            best_score = primary_model.decision_feedback(x_i.reshape(1, -1))[0]

            velocities = np.zeros_like(pop)
            personal_best = pop.copy()
            personal_best_scores = primary_model.decision_feedback(pop)

            for step in range(self.cfg.gsgo_iterations):
                scores = primary_model.decision_feedback(pop)

                improved = scores < personal_best_scores
                personal_best[improved] = pop[improved]
                personal_best_scores[improved] = scores[improved]

                idx_best = np.argmin(scores)
                if scores[idx_best] < best_score:
                    best_score = scores[idx_best]
                    best_x = pop[idx_best].copy()

                # GSGO Growing: เพิ่ม particle ใหม่ทุก 10 steps
                if step % 10 == 9 and len(pop) < self.cfg.gsgo_population * 2:
                    new_p = best_x + np.random.uniform(-eps * 0.5, eps * 0.5, (5, d))
                    pop = np.vstack([pop, self._apply_constraints(new_p)])
                    velocities = np.vstack([velocities, np.zeros((5, d))])
                    personal_best = np.vstack([personal_best, new_p])
                    personal_best_scores = np.append(
                        personal_best_scores, primary_model.decision_feedback(new_p)
                    )

                w, c1, c2 = 0.5, 1.5, 1.5
                r1 = np.random.rand(*pop.shape)
                r2 = np.random.rand(*pop.shape)
                velocities = (
                    w * velocities
                    + c1 * r1 * (personal_best - pop)
                    + c2 * r2 * (best_x - pop)
                )
                pop = self._apply_constraints(pop + velocities)

            X_adv_gsgo[i] = best_x

            # เลือก top-k solutions จาก final population
            final_scores = primary_model.decision_feedback(pop)
            top_k_idx = np.argsort(final_scores)[:k]
            # pad ถ้า pop น้อยกว่า k
            if len(top_k_idx) < k:
                pad = np.tile(best_x, (k - len(top_k_idx), 1))
                top_k_pool[i] = np.vstack([pop[top_k_idx], pad])
            else:
                top_k_pool[i] = pop[top_k_idx]

        return X_adv_gsgo, top_k_pool

    # ─────────────────────────────────────────────────────────────────────
    # Round 2: GA — Local Refinement
    # รับ GSGO top-k solutions เป็น initial population
    # ─────────────────────────────────────────────────────────────────────
    def _ga_local_refine(
        self,
        X: np.ndarray,
        primary_model: PrimaryDetectionModel,
        anomaly_scores: np.ndarray,
        gsgo_top_k: np.ndarray,          # (n, top_k, d)
    ) -> np.ndarray:
        """
        GA local refinement
        Initial population = GSGO top-k solutions (ไม่ random จาก scratch)
        → crossover + mutation เพื่อปรับ L2 ต่ำลงและ ASR คงสูง
        """
        n, d = X.shape
        epsilons = self._adaptive_epsilon(anomaly_scores)
        X_adv_ga = X.copy()

        for i in range(n):
            eps = float(epsilons[i])
            x_i = X[i].copy()
            k = gsgo_top_k.shape[1]

            # Initial population = GSGO top-k + random perturbations รอบๆ
            gsgo_seeds = gsgo_top_k[i]  # (k, d)
            n_random = max(0, self.cfg.ga_population - k)
            if n_random > 0:
                rand_pop = x_i + np.random.uniform(-eps, eps, (n_random, d))
                rand_pop = self._apply_constraints(rand_pop)
                pop = np.vstack([gsgo_seeds, rand_pop])
            else:
                pop = gsgo_seeds[:self.cfg.ga_population].copy()
            pop = self._apply_constraints(pop)

            for gen in range(self.cfg.ga_generations):
                scores = primary_model.decision_feedback(pop)
                fitness = -scores

                exp_fit = np.exp(fitness - fitness.max())
                probs = exp_fit / exp_fit.sum()

                elite_n = max(2, self.cfg.ga_population // 5)
                elite_idx = np.argsort(scores)[:elite_n]
                elites = pop[elite_idx].copy()

                children = []
                while len(children) < self.cfg.ga_population - elite_n:
                    p1_idx = np.random.choice(len(pop), p=probs)
                    p2_idx = np.random.choice(len(pop), p=probs)
                    mask = np.random.rand(d) > 0.5
                    child = np.where(mask, pop[p1_idx], pop[p2_idx])
                    mut_mask = np.random.rand(d) < self.cfg.ga_mutation_rate
                    child[mut_mask] += np.random.uniform(-eps * 0.5, eps * 0.5, mut_mask.sum())
                    child = self._apply_constraints(child)
                    children.append(child)

                pop = np.vstack([elites, np.array(children)])

            final_scores = primary_model.decision_feedback(pop)
            best_idx = np.argmin(final_scores)
            X_adv_ga[i] = pop[best_idx]

        return X_adv_ga

    # ─────────────────────────────────────────────────────────────────────
    # GSGA Hybrid Attack — Main Entry Point
    # ─────────────────────────────────────────────────────────────────────
    def gsga_attack(
        self,
        X: np.ndarray,
        primary_model: PrimaryDetectionModel,
        if_model: "AuxiliaryAnomalyModel",
    ) -> Dict:
        """
        GSGA Hybrid Attack:
          1. GSGO global search → top-k solutions
          2. GA local refinement → รับ GSGO top-k เป็น initial pop
          3. Per-sample selection: เลือกดีที่สุดจาก GSGO vs GA ต่อตัว
             เกณฑ์: ASR + L2 ต่ำ + anomaly score ต่ำ
          4. Pool ทั้งหมดเข้า Replay Buffer

        Returns dict ที่ประกอบด้วย:
          X_adv_best   : adversarial samples ที่ดีที่สุดต่อ sample
          X_adv_gsgo   : GSGO output (สำหรับ logging)
          X_adv_ga     : GA output (สำหรับ logging)
          metrics      : ASR, L2, anomaly shift ของ GSGA ensemble
          per_sample_winner: 'GSGO' หรือ 'GA' ต่อ sample
        """
        anomaly_scores = if_model.score(X)

        # ── Round 1: GSGO Global Search ───────────────────────────────────
        log("GSGA", "Round 1: GSGO global search...")
        t_gsgo = time.time()
        X_adv_gsgo, gsgo_top_k = self._gsgo_global_search(X, primary_model, anomaly_scores)
        runtime_gsgo = time.time() - t_gsgo
        log("GSGA", f"GSGO done  ({runtime_gsgo:.2f}s)  → top-{self.cfg.gsgo_top_k} solutions/sample ส่งให้ GA")

        # ── Round 2: GA Local Refinement (seed จาก GSGO) ─────────────────
        log("GSGA", "Round 2: GA local refinement (seeded from GSGO top-k)...")
        t_ga = time.time()
        X_adv_ga = self._ga_local_refine(X, primary_model, anomaly_scores, gsgo_top_k)
        runtime_ga = time.time() - t_ga
        log("GSGA", f"GA done  ({runtime_ga:.2f}s)")

        # ── Per-sample Selection: เลือกดีที่สุดจาก GSGO vs GA ───────────
        scores_orig  = primary_model.decision_feedback(X)
        scores_gsgo  = primary_model.decision_feedback(X_adv_gsgo)
        scores_ga    = primary_model.decision_feedback(X_adv_ga)
        anom_gsgo    = if_model.score(X_adv_gsgo)
        anom_ga      = if_model.score(X_adv_ga)
        l2_gsgo      = np.linalg.norm(X_adv_gsgo - X, axis=1)
        l2_ga        = np.linalg.norm(X_adv_ga - X, axis=1)

        X_adv_best = np.zeros_like(X)
        per_sample_winner = []

        for i in range(len(X)):
            # เกณฑ์: score ต่ำ (หลอกได้) + L2 ต่ำ + anomaly ต่ำ (หลบ IF)
            # normalize แต่ละเกณฑ์แล้วรวม weighted sum
            score_win_gsgo = scores_gsgo[i] + 0.3 * l2_gsgo[i] - 0.2 * anom_gsgo[i]
            score_win_ga   = scores_ga[i]   + 0.3 * l2_ga[i]   - 0.2 * anom_ga[i]

            if score_win_gsgo <= score_win_ga:
                X_adv_best[i] = X_adv_gsgo[i]
                per_sample_winner.append("GSGO")
            else:
                X_adv_best[i] = X_adv_ga[i]
                per_sample_winner.append("GA")

        n_gsgo_won = per_sample_winner.count("GSGO")
        n_ga_won   = per_sample_winner.count("GA")
        log("GSGA", f"Per-sample selection: GSGO won={n_gsgo_won}  GA won={n_ga_won}")

        # ── Compute GSGA Ensemble Metrics ─────────────────────────────────
        scores_best = primary_model.decision_feedback(X_adv_best)
        l2_best     = float(np.mean(np.linalg.norm(X_adv_best - X, axis=1)))
        anom_best   = if_model.score(X_adv_best)
        anom_shift  = float(np.mean(anomaly_scores) - np.mean(anom_best))

        metrics = {
            "GSGO_L2":     round(float(np.mean(l2_gsgo)), 5),
            "GA_L2":       round(float(np.mean(l2_ga)), 5),
            "GSGA_L2":     round(l2_best, 5),
            "GSGO_runtime_sec": round(runtime_gsgo, 3),
            "GA_runtime_sec":   round(runtime_ga, 3),
            "total_runtime_sec": round(runtime_gsgo + runtime_ga, 3),
            "n_gsgo_won":  n_gsgo_won,
            "n_ga_won":    n_ga_won,
            "anomaly_shift": round(anom_shift, 4),
        }

        log("GSGA", f"GSGA Ensemble L2={l2_best:.5f}  "
                    f"(GSGO={metrics['GSGO_L2']:.5f}  GA={metrics['GA_L2']:.5f})  "
                    f"ΔAnomaly={anom_shift:.4f}")
        log("GSGA", f"Total GSGA runtime: {metrics['total_runtime_sec']:.2f}s")

        return {
            "X_adv_best":         X_adv_best,
            "X_adv_gsgo":         X_adv_gsgo,
            "X_adv_ga":           X_adv_ga,
            "X_adv_pool":         np.vstack([X_adv_gsgo, X_adv_ga]),  # ทั้งหมดสำหรับ Replay Buffer
            "metrics":            metrics,
            "per_sample_winner":  per_sample_winner,
            "scores_best":        scores_best,
        }

    def compute_asr(
        self,
        X_orig: np.ndarray,
        X_adv_best: np.ndarray,
        primary_model: PrimaryDetectionModel,
        if_model: "AuxiliaryAnomalyModel",
        y_true: Optional[np.ndarray] = None,
    ) -> Dict:
        """คำนวณ ASR, FNR, HybridDetRate สำหรับ GSGA output"""
        preds_adv, _ = primary_model.predict(X_adv_best)

        if y_true is not None and (y_true == 1).sum() > 0:
            attack_mask = y_true == 1
            asr = float(np.mean(preds_adv[attack_mask] == 0))
            n_attacked = int(attack_mask.sum())
            n_evaded   = int((preds_adv[attack_mask] == 0).sum())
        else:
            preds_orig, _ = primary_model.predict(X_orig)
            attack_mask = preds_orig == 1
            if attack_mask.sum() > 0:
                asr = float(np.mean(preds_adv[attack_mask] == 0))
                n_attacked = int(attack_mask.sum())
                n_evaded   = int((preds_adv[attack_mask] == 0).sum())
            else:
                asr, n_attacked, n_evaded = 0.0, 0, 0

        l2 = float(np.mean(np.linalg.norm(X_adv_best - X_orig, axis=1)))
        if_orig = if_model.score(X_orig)
        if_adv  = if_model.score(X_adv_best)
        anomaly_shift = float(np.mean(if_orig) - np.mean(if_adv))

        return {
            "ASR":               round(asr, 4),
            "FNR":               round(asr, 4),
            "n_attack_samples":  n_attacked,
            "n_evaded":          n_evaded,
            "Attack_Cost_L2":    round(l2, 5),
            "Anomaly_Score_Shift": round(anomaly_shift, 4),
        }


# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 5 — AUXILIARY ANOMALY DETECTION MODEL (Unsupervised — Isolation Forest)
# ══════════════════════════════════════════════════════════════════════════════

class AuxiliaryAnomalyModel:
    """
    Isolation Forest — Anomaly & OOD Detection
    NEW: Online retraining จาก replay buffer
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = IsolationForest(
            n_estimators=cfg.if_n_estimators,
            contamination=cfg.if_contamination,
            random_state=cfg.random_state,
            n_jobs=1,          # Windows: ใช้ 1 เพื่อหลีกเลี่ยง joblib parallel crash
        )
        self.trained = False

    def fit(self, X_train: np.ndarray):
        section("BLOCK 5 — AUXILIARY ANOMALY MODEL (Isolation Forest)")
        t0 = time.time()
        self.model.fit(X_train)
        self.trained = True
        log("IF", f"Training complete  ({time.time()-t0:.2f}s)  "
                  f"n_estimators={self.cfg.if_n_estimators}  "
                  f"contamination={self.cfg.if_contamination}")

    def score(self, X: np.ndarray) -> np.ndarray:
        """score_samples: ยิ่งสูง (ใกล้ 0) = ยิ่งปกติ  ยิ่งต่ำ = ยิ่ง anomaly"""
        return self.model.score_samples(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """1 = normal, -1 = anomaly"""
        return self.model.predict(X)

    def online_retrain(self, X_combined: np.ndarray):
        """NEW: Online retraining เมื่อ replay buffer เต็ม"""
        log("IF", f"Online retraining with {len(X_combined)} samples (replay buffer)...")
        t0 = time.time()
        self.model = IsolationForest(
            n_estimators=self.cfg.if_n_estimators,
            contamination=self.cfg.if_contamination,
            random_state=self.cfg.random_state,
            n_jobs=1,
        )
        self.model.fit(X_combined)
        log("IF", f"Online retrain complete  ({time.time()-t0:.2f}s)")


# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 6 — HYBRID DECISION FUSION MODULE
# ══════════════════════════════════════════════════════════════════════════════

class HybridDecisionFusionModule:
    """
    Hybrid: LightGBM + Isolation Forest
    - IF score normalize ก่อน fuse (scale fix)
    - LightGBM Oracle แทน sklearn GBM — เร็วกว่า 10–20x
    - Confidence Routing → borderline → LightGBM Oracle
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._oracle = None
        self._has_oracle = False

    def fit_oracle(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train LightGBM Oracle สำหรับ borderline confidence routing"""
        section("BLOCK 6 — HYBRID FUSION MODULE")

        unique_classes = np.unique(y_train)
        if len(unique_classes) < 2:
            log("FUSION", f"Oracle skipped: y_train มีแค่ class {unique_classes}")
            self._has_oracle = False
            return

        nan_in_X = int(np.isnan(X_train).sum())
        if nan_in_X > 0:
            X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)

        if LGBM_AVAILABLE:
            log("FUSION", "Training LightGBM Oracle for confidence routing...")
            t0 = time.time()
            self._oracle = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                n_jobs=1,
                random_state=self.cfg.random_state,
                verbose=-1,
            )
            self._oracle.fit(X_train, y_train)
            self._has_oracle = True
            log("FUSION", f"LightGBM Oracle training complete  ({time.time()-t0:.2f}s)")
        else:
            from sklearn.ensemble import GradientBoostingClassifier
            log("FUSION", "Training GradientBoosting Oracle (fallback)...")
            t0 = time.time()
            self._oracle = GradientBoostingClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                random_state=self.cfg.random_state
            )
            self._oracle.fit(X_train, y_train)
            self._has_oracle = True
            log("FUSION", f"Oracle training complete  ({time.time()-t0:.2f}s)")

    def fuse(
        self,
        lgbm_scores: np.ndarray,
        if_scores: np.ndarray,
        X: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Weighted fusion:
          1. Normalize IF score → [0,1] ก่อน (scale fix)
          2. fused = w_lgbm × P_lgbm + w_if × P_if_attack
          3. borderline → LightGBM Oracle
        """
        # Normalize IF score → [0,1] (scale fix — ของเดิม IF ไม่ได้ normalize)
        if_min, if_max = if_scores.min(), if_scores.max()
        if_norm = (if_scores - if_min) / (max(if_max - if_min, 1e-8))
        if_attack = 1.0 - if_norm  # สูง = anomaly = attack

        fused = self.cfg.rf_weight * lgbm_scores + self.cfg.if_weight * if_attack

        # Confidence Routing → LightGBM Oracle
        if self._has_oracle and X is not None:
            borderline = (
                (lgbm_scores >= self.cfg.routing_low) &
                (lgbm_scores <= self.cfg.routing_high)
            )
            n_border = int(borderline.sum())
            if n_border > 0:
                oracle_proba_all = self._oracle.predict_proba(X[borderline])
                oracle_classes = list(self._oracle.classes_)
                if 1 in oracle_classes:
                    oracle_proba = oracle_proba_all[:, oracle_classes.index(1)]
                else:
                    oracle_proba = np.zeros(n_border)
                fused[borderline] = (fused[borderline] + oracle_proba) / 2.0
                log("FUSION", f"Confidence routing: {n_border} borderline samples → LightGBM Oracle")

        return fused

    def predict(self, fused_scores: np.ndarray, threshold: float = None) -> np.ndarray:
        t = threshold if threshold is not None else self.cfg.fusion_threshold
        return (fused_scores >= t).astype(int)


# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 7 — DECISION LOOP (Iterative Hardening)
# ══════════════════════════════════════════════════════════════════════════════

class DecisionLoop:
    """
    Iterative Hardening Loop — Defense-aware feedback loop
    Stopping Criteria:
      1. max iterations (2–3 rounds)
      2. ASR convergence
      3. anomaly score threshold exceeded

    NEW: Memory Replay Buffer → online retraining ของ Isolation Forest
    """

    def __init__(
        self,
        cfg: Config,
        rf_model: PrimaryDetectionModel,
        if_model: AuxiliaryAnomalyModel,
        threat: GrayBoxThreatModel,
        fusion: HybridDecisionFusionModule,
    ):
        self.cfg = cfg
        self.rf = rf_model
        self.if_model = if_model
        self.threat = threat
        self.fusion = fusion

        # NEW: Replay buffer
        self.replay_buffer: deque = deque(maxlen=cfg.replay_buffer_size)
        self._adv_count = 0

    def _stopping_check(
        self, iteration: int, asr_history: List[float], mean_anomaly: float
    ) -> Tuple[bool, str]:
        if iteration >= self.cfg.max_iterations:
            return True, f"max_iterations ({self.cfg.max_iterations}) reached"
        if len(asr_history) >= 2:
            delta = abs(asr_history[-1] - asr_history[-2])
            if delta < self.cfg.asr_convergence_delta:
                return True, f"ASR convergence (Δ={delta:.4f} < {self.cfg.asr_convergence_delta})"
        if mean_anomaly < self.cfg.anomaly_stop_threshold:
            return True, f"anomaly score {mean_anomaly:.4f} exceeded threshold"
        return False, ""

    def run(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        preprocessor: DataPreprocessor,
    ) -> Dict:
        section("BLOCK 7 — DECISION LOOP (Iterative Adversarial Hardening)")

        all_iter_results = []
        asr_history: List[float] = []

        # ── Drift Detection (NEW) ─────────────────────────────────────────
        drift = preprocessor.detect_drift(X_test)
        log("DRIFT", f"Drift detected: {drift['drift_detected']}  "
                     f"ratio={drift['drift_ratio']:.1%}  "
                     f"features={len(drift['drifted_features'])}")
        if drift["drifted_features"]:
            for f in drift["drifted_features"][:5]:
                log("DRIFT", f"  ↳ {f['feature']}  KS={f['ks_stat']}  p={f['p_value']}")

        for iteration in range(1, self.cfg.max_iterations + 1):
            print(f"\n  ┌─ Iteration {iteration}/{self.cfg.max_iterations} " + "─"*38)

            # ── Decision Feedback from Primary Model ──────────────────────
            rf_scores_all = self.rf.decision_feedback(X_test)
            if_scores_all = self.if_model.score(X_test)
            mean_anomaly = float(np.mean(if_scores_all))
            log("LOOP", f"decision feedback / prediction score  mean_anomaly={mean_anomaly:.4f}")

            # ── NEW: Early-Exit Fast Path ─────────────────────────────────
            confident_benign_mask = rf_scores_all < (1.0 - self.cfg.early_exit_confidence)
            n_exit = int(confident_benign_mask.sum())
            eval_mask = ~confident_benign_mask
            X_eval = X_test[eval_mask]
            y_eval = y_test[eval_mask]
            log("FAST-EXIT", f"{n_exit}/{len(X_test)} samples skipped (confident benign ≥ {self.cfg.early_exit_confidence:.0%})")

            if len(X_eval) == 0:
                log("LOOP", "All samples passed early-exit — no adversarial eval needed")
                break

            # ── Anomaly scores สำหรับ adversarial inputs ──────────────────
            if_scores_eval = self.if_model.score(X_eval)

            # ── Generate GSGA Hybrid Adversarial Samples ──────────────────
            log("THREAT", "Generating GSGA Hybrid adversarial samples (GSGO → GA pipeline)...")
            t_total = time.time()
            gsga_result = self.threat.gsga_attack(X_eval, self.rf, self.if_model)
            X_adv_best  = gsga_result["X_adv_best"]
            gsga_metrics = gsga_result["metrics"]

            # ── Compute ASR for GSGA ensemble ────────────────────────────
            asr_result = self.threat.compute_asr(
                X_eval, X_adv_best, self.rf, self.if_model, y_true=y_eval
            )
            best_asr = asr_result["ASR"]
            asr_history.append(best_asr)

            log("GSGA", f"┌─ GSGO │ L2={gsga_metrics['GSGO_L2']:.5f}  "
                        f"runtime={gsga_metrics['GSGO_runtime_sec']:.2f}s")
            log("GSGA", f"├─ GA   │ L2={gsga_metrics['GA_L2']:.5f}  "
                        f"runtime={gsga_metrics['GA_runtime_sec']:.2f}s")
            log("GSGA", f"└─ GSGA │ L2={gsga_metrics['GSGA_L2']:.5f}  "
                        f"ASR={best_asr:.4f}  "
                        f"GSGO_won={gsga_metrics['n_gsgo_won']}  "
                        f"GA_won={gsga_metrics['n_ga_won']}  "
                        f"total={gsga_metrics['total_runtime_sec']:.2f}s")
            log("GSGA", f"ASR={asr_result['ASR']:.4f}  "
                        f"FNR={asr_result['FNR']:.4f}  "
                        f"evaded={asr_result['n_evaded']}/{asr_result['n_attack_samples']}  "
                        f"ΔAnomaly={asr_result['Anomaly_Score_Shift']:.4f}")

            # ── Replay Buffer — เก็บ pool ทั้งหมด (GSGO + GA) ────────────
            X_adv_pool = gsga_result["X_adv_pool"]  # GSGO + GA ทั้งหมด
            for sample in X_adv_pool:
                self.replay_buffer.append(sample.copy())
                self._adv_count += 1

            if self._adv_count % self.cfg.online_retrain_every == 0 and len(self.replay_buffer) >= 50:
                buf_arr = np.array(self.replay_buffer)
                combined = np.vstack([X_eval, buf_arr])
                self.if_model.online_retrain(combined)

            # ── Hybrid Fusion on adversarial samples ──────────────────────
            rf_adv = self.rf.decision_feedback(X_adv_best)
            if_adv = self.if_model.score(X_adv_best)
            fused_adv = self.fusion.fuse(rf_adv, if_adv, X_adv_best)
            preds_adv = self.fusion.predict(fused_adv)

            if y_eval.sum() > 0:
                hybrid_det = float(np.mean(preds_adv[y_eval == 1] == 1))
            else:
                hybrid_det = float(np.mean(preds_adv == 1))
            log("FUSION", f"Hybrid detection rate on GSGA adv samples = {hybrid_det:.4f}")

            iter_result = {
                "iteration":                    iteration,
                "n_evaluated":                  len(X_eval),
                "n_early_exit":                 n_exit,
                "mean_anomaly_score":           round(mean_anomaly, 4),
                "best_algorithm":               "GSGA",
                "asr":                          best_asr,
                "gsga_metrics":                 gsga_metrics,
                "asr_result":                   asr_result,
                "hybrid_detection_rate_on_adv": round(hybrid_det, 4),
            }
            all_iter_results.append(iter_result)

            # ── Stopping Criteria ──────────────────────────────────────────
            stop, reason = self._stopping_check(iteration, asr_history, mean_anomaly)
            if stop:
                log("STOP", f"Reason: {reason}")
                break

            print(f"  └─ End Iteration {iteration}" + "─"*42)

        return all_iter_results


# ══════════════════════════════════════════════════════════════════════════════
# BLOCK 8 — FINAL OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

class FinalOutput:
    """
    Final prediction: attack / not attack
    ใช้ Hybrid Fusion บน full test set
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def run(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        rf_model: PrimaryDetectionModel,
        if_model: AuxiliaryAnomalyModel,
        fusion: HybridDecisionFusionModule,
        feature_names: List[str],
    ) -> Dict:
        section("BLOCK 8 — FINAL OUTPUT (attack / not attack)")

        rf_scores = rf_model.decision_feedback(X_test)
        if_scores = if_model.score(X_test)
        fused_scores = fusion.fuse(rf_scores, if_scores, X_test)
        predictions = fusion.predict(fused_scores)

        n_attack = int(predictions.sum())
        n_benign = int((predictions == 0).sum())

        log("OUTPUT", f"Total samples: {len(predictions)}")
        log("OUTPUT", f"  → ATTACK detected : {n_attack}")
        log("OUTPUT", f"  → BENIGN          : {n_benign}")

        # ── Evaluation Metrics ────────────────────────────────────────────
        print(f"\n{'─'*62}")
        print("  EVALUATION METRICS (vs ground truth)")
        print(f"{'─'*62}")

        # ตรวจ classes ที่มีจริงก่อน ป้องกัน 1-class error
        present_classes = sorted(np.unique(np.concatenate([y_test, predictions])))
        name_map = {0: "Benign", 1: "Attack"}
        present_names = [name_map.get(c, str(c)) for c in present_classes]
        print(classification_report(y_test, predictions,
                                    labels=present_classes,
                                    target_names=present_names))

        # Confusion matrix รองรับทั้ง 1-class และ 2-class
        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        # AUC ต้องการ 2 classes
        unique_y = np.unique(y_test)
        if len(unique_y) >= 2:
            auc = roc_auc_score(y_test, fused_scores)
        else:
            auc = float('nan')
            log("OUTPUT", "AUC skipped: y_test มีแค่ 1 class")

        f1 = f1_score(y_test, predictions, zero_division=0)

        print(f"  Confusion Matrix:")
        print(f"           Pred:Benign  Pred:Attack")
        print(f"  True:Benign    {tn:6d}       {fp:6d}")
        print(f"  True:Attack    {fn:6d}       {tp:6d}")
        print(f"\n  AUC-ROC : {auc:.4f}" if not (isinstance(auc, float) and auc != auc) else "\n  AUC-ROC : N/A (1 class)")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  FPR     : {fp/(fp+tn+1e-8):.4f}")
        print(f"  FNR     : {fn/(fn+tp+1e-8):.4f}")

        # ── Feature Importance ────────────────────────────────────────────
        model_name = "LightGBM" if LGBM_AVAILABLE else "RandomForest"
        print(f"\n{'─'*62}")
        print(f"  TOP 10 FEATURE IMPORTANCE ({model_name})")
        print(f"{'─'*62}")
        fi_df = rf_model.feature_importance(feature_names, top_n=10)
        total_imp = fi_df["importance"].sum()
        for _, row in fi_df.iterrows():
            pct = (row["importance"] / total_imp * 100) if total_imp > 0 else 0
            bar_len = int(pct / 2)           # 100% = 50 chars
            bar = "█" * bar_len
            bar_empty = "░" * (50 - bar_len)
            print(f"  {row['feature']:25s} {pct:5.1f}%  [{bar}{bar_empty}]")

        # ── SHAP Feature Importance (ถ้ามี) ─────────────────────────────
        if SHAP_AVAILABLE:
            print(f"\n{'─'*62}")
            print(f"  SHAP FEATURE IMPORTANCE (explainability)")
            print(f"{'─'*62}")
            n_shap = min(500, len(X_test))
            idx_shap = np.random.RandomState(42).choice(len(X_test), n_shap, replace=False)
            shap_df = rf_model.shap_importance(X_test[idx_shap], feature_names)
            if shap_df is not None:
                total_shap = shap_df["shap_importance"].sum()
                for _, row in shap_df.head(10).iterrows():
                    pct = (row["shap_importance"] / total_shap * 100) if total_shap > 0 else 0
                    bar_len = int(pct / 2)
                    bar = "█" * bar_len
                    bar_empty = "░" * (50 - bar_len)
                    print(f"  {row['feature']:25s} {pct:5.1f}%  [{bar}{bar_empty}]")

        return {
            "predictions": predictions.tolist(),
            "fused_scores": fused_scores.tolist(),
            "n_attack": n_attack,
            "n_benign": n_benign,
            "auc": round(auc, 4),
            "f1": round(f1, 4),
            "confusion_matrix": {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)},
        }


# ══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON BENCHMARK
# เปรียบเทียบ 4 variants:
#   1. LightGBM Only
#   2. Hybrid (LightGBM + IF)
#   3. Hybrid + Online Retrain
#   4. Full (LightGBM + IF + GSGA)
# Metrics: ASR, Decision Rate, AUC, F1
# ══════════════════════════════════════════════════════════════════════════════

class ModelComparisonBenchmark:
    """
    เปรียบเทียบ 4 model variants บน test set + adversarial samples
    เพื่อแสดงผลกระทบของแต่ละ component ต่อ ASR, Decision Rate, AUC, F1
    """

    def __init__(
        self,
        cfg: Config,
        rf_model: PrimaryDetectionModel,
        if_model: AuxiliaryAnomalyModel,
        fusion: HybridDecisionFusionModule,
        threat: GrayBoxThreatModel,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        n_adv_samples: int = 150,
    ):
        self.cfg = cfg
        self.rf = rf_model
        self.if_model = if_model
        self.fusion = fusion
        self.threat = threat
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.n_adv_samples = n_adv_samples

        # เก็บผลลัพธ์
        self.results: Dict[str, Dict] = {}

    # ── Helper: คำนวณ metrics ────────────────────────────────────────────────
    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        scores: np.ndarray,
        X_adv: Optional[np.ndarray],
        X_orig: Optional[np.ndarray],
        preds_on_adv: Optional[np.ndarray],
        label: str,
    ) -> Dict:
        """
        คำนวณ ASR, Decision Rate, AUC, F1

        ASR (Attack Success Rate):
            สัดส่วน adversarial samples ที่หลอก model ได้ (attack → classified as benign)
            สูง = model ถูกหลอกได้ง่าย (แย่), ต่ำ = model แกร่ง (ดี)

        Decision Rate:
            สัดส่วน samples ที่ถูก classify เป็น attack จาก test set ปกติ
            = TP + FP / total → อัตราการตัดสินใจแจ้งเตือน

        AUC-ROC:
            Area Under ROC Curve บน test set ปกติ

        F1-Score:
            Harmonic mean ของ Precision และ Recall บน test set ปกติ
        """
        metrics: Dict = {}

        # ── F1 & AUC (บน clean test set) ─────────────────────────────────
        metrics["F1"] = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
        unique_y = np.unique(y_true)
        if len(unique_y) >= 2:
            metrics["AUC"] = round(float(roc_auc_score(y_true, scores)), 4)
        else:
            metrics["AUC"] = float("nan")

        # ── Decision Rate (อัตราแจ้งเตือนจาก test set ปกติ) ─────────────
        metrics["DecisionRate"] = round(float(np.mean(y_pred == 1)), 4)

        # ── ASR (บน adversarial samples) ─────────────────────────────────
        if X_adv is not None and preds_on_adv is not None and X_orig is not None:
            attack_mask = self.y_test[:self.n_adv_samples] == 1
            if attack_mask.sum() > 0:
                asr = float(np.mean(preds_on_adv[attack_mask] == 0))
            else:
                # fallback: เทียบกับ pred ต้นฉบับ
                preds_orig, _ = self.rf.predict(X_orig)
                orig_attack = preds_orig == 1
                if orig_attack.sum() > 0:
                    asr = float(np.mean(preds_on_adv[orig_attack] == 0))
                else:
                    asr = 0.0
            metrics["ASR"] = round(asr, 4)
        else:
            # ไม่มี adv eval → ASR = N/A
            metrics["ASR"] = float("nan")

        return metrics

    # ── Variant 1: LightGBM Only ─────────────────────────────────────────────
    def _eval_lgbm_only(self, X_adv: np.ndarray, X_orig: np.ndarray) -> Dict:
        log("BENCH", "Evaluating: [1] LightGBM Only ...")
        preds, scores = self.rf.predict(self.X_test)

        # ASR: LightGBM ตัดสินใจเองบน adversarial
        preds_adv, _ = self.rf.predict(X_adv)

        return self._compute_metrics(
            self.y_test, preds, scores,
            X_adv, X_orig, preds_adv,
            label="LightGBM Only",
        )

    # ── Variant 2: Hybrid (LightGBM + IF) ───────────────────────────────────
    def _eval_hybrid(self, X_adv: np.ndarray, X_orig: np.ndarray) -> Dict:
        log("BENCH", "Evaluating: [2] Hybrid (LightGBM + IF) ...")
        rf_scores = self.rf.decision_feedback(self.X_test)
        if_scores = self.if_model.score(self.X_test)
        fused = self.fusion.fuse(rf_scores, if_scores, self.X_test)
        preds = self.fusion.predict(fused)

        # ASR: Hybrid fusion บน adversarial
        rf_adv = self.rf.decision_feedback(X_adv)
        if_adv = self.if_model.score(X_adv)
        fused_adv = self.fusion.fuse(rf_adv, if_adv, X_adv)
        preds_adv = self.fusion.predict(fused_adv)

        return self._compute_metrics(
            self.y_test, preds, fused,
            X_adv, X_orig, preds_adv,
            label="Hybrid",
        )

    # ── Variant 3: Hybrid + Online Retrain ──────────────────────────────────
    def _eval_hybrid_online(self, X_adv: np.ndarray, X_orig: np.ndarray) -> Dict:
        log("BENCH", "Evaluating: [3] Hybrid + Online Retrain ...")

        # Online retrain IF ด้วย adversarial samples
        import copy
        if_retrained = AuxiliaryAnomalyModel(self.cfg)
        combined_retrain = np.vstack([self.X_train, X_adv])
        if_retrained.model = IsolationForest(
            n_estimators=self.cfg.if_n_estimators,
            contamination=self.cfg.if_contamination,
            random_state=self.cfg.random_state,
            n_jobs=1,
        )
        if_retrained.model.fit(combined_retrain)
        if_retrained.trained = True
        log("BENCH", f"  IF retrained with {len(combined_retrain)} samples (train + adv)")

        # Evaluate on clean test set with retrained IF
        rf_scores = self.rf.decision_feedback(self.X_test)
        if_scores = if_retrained.score(self.X_test)
        fused = self.fusion.fuse(rf_scores, if_scores, self.X_test)
        preds = self.fusion.predict(fused)

        # ASR: Hybrid+Retrain fusion บน adversarial (ใช้ IF ที่ retrain แล้ว)
        rf_adv = self.rf.decision_feedback(X_adv)
        if_adv = if_retrained.score(X_adv)
        fused_adv = self.fusion.fuse(rf_adv, if_adv, X_adv)
        preds_adv = self.fusion.predict(fused_adv)

        return self._compute_metrics(
            self.y_test, preds, fused,
            X_adv, X_orig, preds_adv,
            label="Hybrid+Online",
        )

    # ── Variant 4: Full (LightGBM + IF + GSGA) ──────────────────────────────
    def _eval_full_gsga(self, loop_results: List[Dict]) -> Dict:
        log("BENCH", "Evaluating: [4] Full (LightGBM + IF + GSGA) ...")

        # ใช้ผลลัพธ์จาก Final Output (full hybrid fusion บน clean test set)
        rf_scores = self.rf.decision_feedback(self.X_test)
        if_scores = self.if_model.score(self.X_test)
        fused = self.fusion.fuse(rf_scores, if_scores, self.X_test)
        preds = self.fusion.predict(fused)

        f1 = round(float(f1_score(self.y_test, preds, zero_division=0)), 4)
        unique_y = np.unique(self.y_test)
        auc = round(float(roc_auc_score(self.y_test, fused)), 4) if len(unique_y) >= 2 else float("nan")
        dec_rate = round(float(np.mean(preds == 1)), 4)

        # ASR: ใช้ค่าเฉลี่ยจาก loop_results (GSGA hardening rounds)
        if loop_results:
            asr = round(float(np.mean([r["asr"] for r in loop_results])), 4)
        else:
            asr = float("nan")

        return {"ASR": asr, "DecisionRate": dec_rate, "AUC": auc, "F1": f1}

    # ── Main: Run All Variants ────────────────────────────────────────────────
    def run(self, loop_results: List[Dict]) -> Dict[str, Dict]:
        section("MODEL COMPARISON BENCHMARK (4 Variants)")

        # ── สร้าง adversarial samples สำหรับ benchmark ────────────────────
        n = min(self.n_adv_samples, len(self.X_test))
        rng = np.random.RandomState(42)
        idx = rng.choice(len(self.X_test), n, replace=False)
        X_adv_eval = self.X_test[idx]

        log("BENCH", f"Generating GSGA adversarial samples for benchmark ({n} samples)...")
        t0 = time.time()
        gsga_result = self.threat.gsga_attack(X_adv_eval, self.rf, self.if_model)
        X_adv = gsga_result["X_adv_best"]
        log("BENCH", f"Adversarial generation done ({time.time()-t0:.2f}s)")

        # ── Evaluate 4 Variants ───────────────────────────────────────────
        self.results["LightGBM Only"]      = self._eval_lgbm_only(X_adv, X_adv_eval)
        self.results["Hybrid (LGBM+IF)"]   = self._eval_hybrid(X_adv, X_adv_eval)
        self.results["Hybrid+OnlineRetrain"]= self._eval_hybrid_online(X_adv, X_adv_eval)
        self.results["Full (LGBM+IF+GSGA)"] = self._eval_full_gsga(loop_results)

        # ── Print Comparison Table ────────────────────────────────────────
        self._print_table()

        return self.results

    # ── Print Pretty Comparison Table ────────────────────────────────────────
    def _print_table(self):
        section("COMPARISON TABLE — ASR / Decision Rate / AUC / F1")

        col_w = 26
        met_w = 14

        # Header
        header = f"  {'Model':<{col_w}}"
        for m in ["ASR↓", "DecisionRate", "AUC↑", "F1↑"]:
            header += f"  {m:^{met_w}}"
        print(f"\n{'─'*90}")
        print(header)
        print(f"{'─'*90}")

        # Notes on metrics direction
        print(f"  {'':>{col_w}}  {'(lower=robust)':^{met_w}}  {'(recall)':^{met_w}}  {'(best=1.0)':^{met_w}}  {'(best=1.0)':^{met_w}}")
        print(f"{'─'*90}")

        # Rows
        variant_order = [
            "LightGBM Only",
            "Hybrid (LGBM+IF)",
            "Hybrid+OnlineRetrain",
            "Full (LGBM+IF+GSGA)",
        ]

        best_vals = {
            "ASR":          min(v["ASR"] for v in self.results.values() if not (isinstance(v["ASR"], float) and v["ASR"] != v["ASR"])),
            "DecisionRate": None,
            "AUC":          max(v["AUC"] for v in self.results.values() if not (isinstance(v["AUC"], float) and v["AUC"] != v["AUC"])),
            "F1":           max(v["F1"]  for v in self.results.values() if not (isinstance(v["F1"],  float) and v["F1"]  != v["F1"])),
        }

        for i, variant in enumerate(variant_order):
            if variant not in self.results:
                continue
            m = self.results[variant]
            row = f"  {i+1}. {variant:<{col_w-3}}"

            for key in ["ASR", "DecisionRate", "AUC", "F1"]:
                val = m[key]
                if isinstance(val, float) and val != val:  # NaN
                    cell = f"{'N/A':^{met_w}}"
                else:
                    val_str = f"{val:.4f}"
                    is_best = (
                        (key == "ASR" and abs(val - best_vals["ASR"]) < 1e-6) or
                        (key == "AUC" and abs(val - best_vals["AUC"]) < 1e-6) or
                        (key == "F1"  and abs(val - best_vals["F1"])  < 1e-6)
                    )
                    marker = " ★" if is_best else "  "
                    cell = f"{val_str+marker:^{met_w}}"
                row += f"  {cell}"

            print(row)

        print(f"{'─'*90}")
        print("  ★ = Best value for that metric")
        print("  ASR↓  : Attack Success Rate — ยิ่งต่ำยิ่งดี (model แกร่ง)")
        print("  DecRate: สัดส่วน samples ที่ถูก classify เป็น Attack จาก test set")
        print("  AUC↑  : Area Under ROC Curve — ยิ่งสูงยิ่งดี")
        print("  F1↑   : F1-Score — ยิ่งสูงยิ่งดี")
        print(f"{'─'*90}\n")

        # ── Delta Analysis ────────────────────────────────────────────────
        print("  IMPROVEMENT vs Baseline (LightGBM Only):")
        baseline = self.results.get("LightGBM Only", {})
        for variant in variant_order[1:]:
            if variant not in self.results:
                continue
            m = self.results[variant]
            parts = []
            for key, direction in [("ASR", -1), ("AUC", 1), ("F1", 1)]:
                b_val = baseline.get(key, float("nan"))
                m_val = m.get(key, float("nan"))
                if isinstance(b_val, float) and b_val != b_val:
                    continue
                if isinstance(m_val, float) and m_val != m_val:
                    continue
                delta = (m_val - b_val) * direction  # positive = improvement
                sign = "+" if delta >= 0 else ""
                arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "─")
                parts.append(f"{key}:{arrow}{sign}{delta:.4f}")
            print(f"    {variant:<28}: {' | '.join(parts)}")
        print()


# ══════════════════════════════════════════════════════════════════════════════
# PAPER TABLES GENERATOR
# เพิ่มส่วนนี้เพื่อสร้างตาราง 8 ตารางสำหรับ paper NCCIT
# ไม่แตะโค้ดเดิมเลย — เรียกใช้ class และ method เดิมทั้งหมด
#
# Table 1 — Dataset Statistics
# Table 2 — Baseline Detection Performance
# Table 3 — Attack Comparison (GSGO/GA/GSGA/DE/CMA-ES)
# Table 4 — ε Sweep (Worst-case Analysis)
# Table 5 — Feature Ablation (top-5/10/20/all)
# Table 6 — Cross-Dataset Comparison (IoT-23 vs Bot-IoT)
# Table 7 — Runtime Analysis
# Table 8 — Statistical Significance (Wilcoxon)
# ══════════════════════════════════════════════════════════════════════════════

class PaperTablesGenerator:
    """
    สร้างตาราง 8 ตารางสำหรับ paper NCCIT
    ใช้ object ที่ train แล้วจาก main pipeline โดยตรง
    ไม่ retrain model ใหม่ → ประหยัดเวลา
    """

    def __init__(
        self,
        cfg: "Config",
        rf_model: "PrimaryDetectionModel",
        if_model: "AuxiliaryAnomalyModel",
        fusion: "HybridDecisionFusionModule",
        threat: "GrayBoxThreatModel",
        prep: "DataPreprocessor",
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        dataset_name: str = "IoT-23",
        n_adv_samples: int = 100,
    ):
        self.cfg         = cfg
        self.rf          = rf_model
        self.if_model    = if_model
        self.fusion      = fusion
        self.threat      = threat
        self.prep        = prep
        self.X_train     = X_train
        self.X_test      = X_test
        self.y_train     = y_train
        self.y_test      = y_test
        self.ds_name     = dataset_name
        self.n_adv       = n_adv_samples
        self.feature_names = prep.feature_names if prep else []

        # เก็บ adversarial results เพื่อใช้ซ้ำข้ามตาราง
        self._adv_cache: Dict[str, np.ndarray] = {}
        self._metrics_cache: Dict[str, Dict]   = {}

        # เก็บผลทุกตาราง
        self.tables: Dict[str, object] = {}

    # ─────────────────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────────────────

    def _ptbl(self, headers: List[str], rows: List[List], col_w: List[int] = None):
        """พิมพ์ตาราง ASCII"""
        if col_w is None:
            col_w = [max(len(str(h)),
                         max((len(str(r[i])) for r in rows), default=0)) + 2
                     for i, h in enumerate(headers)]
        line = "  " + "─" * (sum(col_w) + len(col_w) * 2)
        head = "  " + "  ".join(f"{str(h):<{w}}" for h, w in zip(headers, col_w))
        print(line); print(head); print(line)
        for row in rows:
            print("  " + "  ".join(f"{str(v):<{w}}" for v, w in zip(row, col_w)))
        print(line)

    @staticmethod
    def _fmt(v, d: int = 4) -> str:
        if isinstance(v, float) and np.isnan(v): return "N/A"
        if isinstance(v, float): return f"{v:.{d}f}"
        return str(v)

    def _adv_eval_idx(self) -> np.ndarray:
        """เลือก index ของ attack samples สำหรับ adversarial eval"""
        rng = np.random.RandomState(42)
        atk_idx = np.where(self.y_test == 1)[0]
        ben_idx = np.where(self.y_test == 0)[0]
        n_atk = min(int(self.n_adv * 0.8), len(atk_idx))
        n_ben = min(self.n_adv - n_atk, len(ben_idx))
        idx = np.concatenate([
            rng.choice(atk_idx, n_atk, replace=False),
            rng.choice(ben_idx, n_ben, replace=False) if n_ben > 0 else np.array([], dtype=int),
        ])
        rng.shuffle(idx)
        return idx

    def _run_attack(self, name: str, X: np.ndarray) -> Tuple[np.ndarray, float]:
        """รัน attack method และ cache ผล"""
        if name in self._adv_cache:
            return self._adv_cache[name], self._metrics_cache[name]["runtime"]

        print(f"  [{name}] running attack on {len(X)} samples...", end=" ", flush=True)
        t0 = time.time()

        if name == "GSGO-only":
            X_adv = self._attack_gsgo_only(X)
        elif name == "GA-only":
            X_adv = self._attack_ga_only(X)
        elif name == "GSGA (ours)":
            result = self.threat.gsga_attack(X, self.rf, self.if_model)
            X_adv = result["X_adv_best"]
        elif name == "DE":
            X_adv = self._attack_de(X)
        elif name == "CMA-ES":
            X_adv = self._attack_cmaes(X)
        else:
            X_adv = X.copy()

        rt = time.time() - t0
        self._adv_cache[name] = X_adv
        self._metrics_cache[name] = {"runtime": rt}
        print(f"done ({rt:.1f}s)")
        return X_adv, rt

    # ── Attack baselines ────────────────────────────────────────────────

    def _attack_gsgo_only(self, X: np.ndarray) -> np.ndarray:
        """GSGO-only (ไม่มี GA refinement)"""
        anomaly_scores = self.if_model.score(X)
        X_adv_gsgo, _ = self.threat._gsgo_global_search(X, self.rf, anomaly_scores)
        return X_adv_gsgo

    def _attack_ga_only(self, X: np.ndarray) -> np.ndarray:
        """GA-only จาก scratch (ไม่มี GSGO seed)"""
        n, d = X.shape
        eps   = self.cfg.base_epsilon
        X_adv = X.copy()
        for i in range(n):
            x_i = X[i].copy()
            pop = np.clip(
                x_i + np.random.uniform(-eps, eps, (self.cfg.ga_population, d)), 0.0, 1.0)
            for _ in range(self.cfg.ga_generations):
                scores  = self.rf.decision_feedback(pop)
                elite_n = max(2, self.cfg.ga_population // 5)
                elites  = pop[np.argsort(scores)[:elite_n]].copy()
                children = []
                while len(children) < self.cfg.ga_population - elite_n:
                    p1 = pop[np.random.randint(len(pop))]
                    p2 = pop[np.random.randint(len(pop))]
                    mask  = np.random.rand(d) > 0.5
                    child = np.where(mask, p1, p2)
                    mut   = np.random.rand(d) < self.cfg.ga_mutation_rate
                    child[mut] += np.random.uniform(-eps * 0.3, eps * 0.3, mut.sum())
                    children.append(np.clip(child, 0.0, 1.0))
                pop = np.vstack([elites, np.array(children)])
            X_adv[i] = pop[np.argmin(self.rf.decision_feedback(pop))]
        return X_adv

    def _attack_de(self, X: np.ndarray) -> np.ndarray:
        """Differential Evolution (DE/rand/1/bin)"""
        n, d  = X.shape
        eps   = self.cfg.base_epsilon
        F, CR = 0.8, 0.9
        pop_n = max(10, self.cfg.ga_population)
        X_adv = X.copy()
        for i in range(n):
            x_i = X[i].copy()
            pop = np.clip(x_i + np.random.uniform(-eps, eps, (pop_n, d)), 0.0, 1.0)
            sc  = self.rf.decision_feedback(pop)
            for _ in range(self.cfg.ga_generations):
                for j in range(pop_n):
                    cands = [k for k in range(pop_n) if k != j]
                    r1, r2, r3 = np.random.choice(cands, 3, replace=False)
                    mutant = pop[r1] + F * (pop[r2] - pop[r3])
                    delta  = mutant - x_i
                    l2     = np.linalg.norm(delta)
                    if l2 > eps:
                        delta = delta * eps / l2
                    trial = np.clip(x_i + delta, 0.0, 1.0)
                    mask  = np.random.rand(d) < CR
                    if not mask.any():
                        mask[np.random.randint(d)] = True
                    trial = np.where(mask, trial, pop[j])
                    ts    = self.rf.decision_feedback(trial.reshape(1, -1))[0]
                    if ts < sc[j]:
                        pop[j], sc[j] = trial, ts
            X_adv[i] = pop[np.argmin(sc)]
        return X_adv

    def _attack_cmaes(self, X: np.ndarray) -> np.ndarray:
        """Simplified diagonal CMA-ES (ไม่ต้องติดตั้ง pycma)"""
        n, d    = X.shape
        eps     = self.cfg.base_epsilon
        max_ev  = max(200, self.cfg.gsgo_population * self.cfg.gsgo_iterations)
        lam     = max(8, 4 + int(3 * np.log(max(d, 2))))
        X_adv   = X.copy()
        for i in range(n):
            x_i   = X[i].copy()
            mean  = np.zeros(d)
            sigma = np.full(d, eps * 0.3)
            best_x, best_s = x_i.copy(), self.rf.decision_feedback(x_i.reshape(1, -1))[0]
            n_ev  = 0
            while n_ev < max_ev:
                offsp = mean + sigma * np.random.randn(lam, d)
                for j in range(lam):
                    l2 = np.linalg.norm(offsp[j])
                    if l2 > eps:
                        offsp[j] = offsp[j] * eps / l2
                cands = np.clip(x_i + offsp, 0.0, 1.0)
                sc    = self.rf.decision_feedback(cands)
                n_ev += lam
                sidx  = np.argsort(sc)
                top   = offsp[sidx[:lam // 2]]
                new_m = top.mean(axis=0)
                sigma *= np.exp(0.1 * (np.abs(new_m - mean) / (eps + 1e-8) - 0.2))
                sigma  = np.clip(sigma, 1e-5, eps)
                mean   = new_m
                if sc[sidx[0]] < best_s:
                    best_s = sc[sidx[0]]
                    best_x = cands[sidx[0]]
            X_adv[i] = best_x
        return X_adv

    def _compute_adv_metrics(
        self,
        X_orig: np.ndarray,
        X_adv: np.ndarray,
        y_true: np.ndarray,
        runtime: float,
        name: str,
    ) -> Dict:
        """คำนวณ metrics ครบสำหรับ adversarial attack"""
        preds_adv, _ = self.rf.predict(X_adv)

        if (y_true == 1).sum() > 0:
            asr = float(np.mean(preds_adv[y_true == 1] == 0))
        else:
            asr = float(np.mean(preds_adv == 0))

        robust_acc = 1.0 - asr
        l2_mean    = float(np.mean(np.linalg.norm(X_adv - X_orig, axis=1)))
        if_preds   = self.if_model.predict(X_adv)
        if_det     = float(np.mean(if_preds == -1))
        n          = max(len(X_orig), 1)

        # per-sample score reduction (สำหรับ Wilcoxon)
        s_orig = self.rf.decision_feedback(X_orig)
        s_adv  = self.rf.decision_feedback(X_adv)

        return {
            "name":          name,
            "ASR":           round(asr, 4),
            "RobustAcc":     round(robust_acc, 4),
            "MeanL2":        round(l2_mean, 5),
            "IF_Det":        round(if_det, 4),
            "t_per_sample":  round(runtime / n, 5),
            "t_total":       round(runtime, 2),
            "_s_orig":       s_orig,   # internal — สำหรับ Wilcoxon
            "_s_adv":        s_adv,    # internal
        }

    # ─────────────────────────────────────────────────────────────────────
    # TABLE 1 — Dataset Statistics
    # ─────────────────────────────────────────────────────────────────────

    def table1_dataset_stats(self, extra_datasets: Dict = None) -> Dict:
        """
        Table 1: สถิติ dataset
        extra_datasets = {"Bot-IoT": {"n_benign":30,"n_attack":470,...}}
        """
        section(f"TABLE 1 — Dataset Statistics")

        n_b  = int((self.y_train == 0).sum() + (self.y_test == 0).sum())
        n_a  = int((self.y_train == 1).sum() + (self.y_test == 1).sum())
        tot  = n_b + n_a
        imb  = f"{n_a/max(n_b,1):.1f}:1"

        rows = [[
            self.ds_name, tot, n_b, n_a,
            len(self.feature_names), imb,
            f"{n_a/tot*100:.1f}%",
        ]]

        if extra_datasets:
            for dname, s in extra_datasets.items():
                tot2 = s.get("n_total", s.get("n_benign", 0) + s.get("n_attack", 0))
                nb2, na2 = s.get("n_benign", 0), s.get("n_attack", 0)
                rows.append([
                    dname, tot2, nb2, na2,
                    s.get("n_features", "N/A"),
                    f"{na2/max(nb2,1):.1f}:1",
                    f"{na2/max(tot2,1)*100:.1f}%",
                ])

        self._ptbl(
            ["Dataset","Total","Benign","Attack","Features","Imb.Ratio","Attack%"],
            rows, col_w=[14,8,8,8,10,12,10],
        )
        print("  → ใส่ตารางนี้ใน §3 Experimental Setup\n")
        self.tables["T1"] = rows
        return {"rows": rows}

    # ─────────────────────────────────────────────────────────────────────
    # TABLE 2 — Baseline Detection Performance
    # ─────────────────────────────────────────────────────────────────────

    def table2_baseline_performance(self) -> Dict:
        """
        Table 2: Clean baseline metrics ก่อนมี adversarial attack
        เพิ่ม Balanced Accuracy, MCC, PR-AUC เพื่อรับมือ reviewer
        เรื่อง imbalanced dataset (Bot-IoT benign=30)
        """
        section(f"TABLE 2 — Baseline Detection Performance [{self.ds_name}]")

        preds, scores = self.rf.predict(self.X_test)
        cm   = confusion_matrix(self.y_test, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        f1   = f1_score(self.y_test, preds, zero_division=0)
        bal  = balanced_accuracy_score(self.y_test, preds)
        mcc  = matthews_corrcoef(self.y_test, preds)
        tpr  = tp / (tp + fn + 1e-8)
        fpr_ = fp / (fp + tn + 1e-8)
        prec = tp / (tp + fp + 1e-8)

        uniq = np.unique(self.y_test)
        auc  = roc_auc_score(self.y_test, scores) if len(uniq) >= 2 else float("nan")

        try:
            pr_c, rc_c, _ = precision_recall_curve(self.y_test, scores)
            pr_auc = sk_auc(rc_c, pr_c)
        except Exception:
            pr_auc = float("nan")

        rows = [
            ["F1-Score",          self._fmt(f1),    "standard metric"],
            ["ROC-AUC",           self._fmt(auc),   ""],
            ["PR-AUC",            self._fmt(pr_auc),"★ ดีกว่า ROC เมื่อ imbalanced"],
            ["Balanced Accuracy", self._fmt(bal),   "★ ใช้เมื่อ imbalanced"],
            ["MCC",               self._fmt(mcc),   "★ ใช้เมื่อ imbalanced"],
            ["TPR (Recall)",      self._fmt(tpr),   ""],
            ["FPR",               self._fmt(fpr_),  ""],
            ["Precision",         self._fmt(prec),  ""],
            ["TP/TN/FP/FN",       f"{tp}/{tn}/{fp}/{fn}", ""],
        ]
        self._ptbl(["Metric","Value","Note"], rows, col_w=[22,10,32])
        print(f"\n  Confusion Matrix [{self.ds_name}]:")
        print(f"             Pred:Benign  Pred:Attack")
        print(f"  True:Benign   {tn:8d}   {fp:8d}")
        print(f"  True:Attack   {fn:8d}   {tp:8d}")
        print(f"\n  → ใส่ตารางนี้ใน §4 Results (clean baseline)\n")

        result = {
            "F1": round(f1,4), "AUC": round(auc,4) if not np.isnan(auc) else "N/A",
            "PR-AUC": round(pr_auc,4) if not np.isnan(pr_auc) else "N/A",
            "BalAcc": round(bal,4), "MCC": round(mcc,4),
            "TPR": round(tpr,4), "FPR": round(fpr_,4), "Prec": round(prec,4),
        }
        self.tables["T2"] = result
        return result

    # ─────────────────────────────────────────────────────────────────────
    # TABLE 3 — Attack Comparison
    # ─────────────────────────────────────────────────────────────────────

    def table3_attack_comparison(self) -> Dict:
        """
        Table 3: เปรียบ 5 attack methods บน GSGA models ที่ train แล้ว
        GSGO-only / GA-only / GSGA(ours) / DE / CMA-ES
        Metrics: ASR, Robust Acc, Mean L2, IF Det, t/sample
        """
        section(f"TABLE 3 — Attack Comparison [{self.ds_name}]")
        print(f"  n_adv={self.n_adv}  ε={self.cfg.base_epsilon}\n")

        idx = self._adv_eval_idx()
        X_ev, y_ev = self.X_test[idx], self.y_test[idx]

        methods = ["GSGO-only", "GA-only", "DE", "CMA-ES", "GSGA (ours)"]
        all_m: Dict[str, Dict] = {}

        for name in methods:
            X_adv, rt = self._run_attack(name, X_ev)
            m = self._compute_adv_metrics(X_ev, X_adv, y_ev, rt, name)
            all_m[name] = m

        # Print table
        best_asr = max(v["ASR"] for v in all_m.values())
        rows = []
        for name in methods:
            m   = all_m[name]
            mk  = " ★" if abs(m["ASR"] - best_asr) < 1e-5 else ""
            our = " ←" if "ours" in name else ""
            rows.append([
                name + our,
                str(m["ASR"]) + mk,
                self._fmt(m["RobustAcc"]),
                self._fmt(m["MeanL2"], 5),
                self._fmt(m["IF_Det"]),
                self._fmt(m["t_per_sample"], 5),
            ])

        self._ptbl(
            ["Method","ASR↑","RobustAcc","MeanL2","IF_Det","t/sample(s)"],
            rows, col_w=[18, 10, 12, 12, 10, 14],
        )
        print("  ★ = Highest ASR   ← = งานเรา (GSGA)")
        print("  ASR↑: ยิ่งสูง = attack ทรงพลังกว่า   RobustAcc = 1 − ASR")
        print("  → ใส่ตารางนี้ใน §4.2 Attack Performance Comparison\n")

        self.tables["T3"] = all_m
        return all_m

    # ─────────────────────────────────────────────────────────────────────
    # TABLE 4 — ε Sweep
    # ─────────────────────────────────────────────────────────────────────

    def table4_epsilon_sweep(
        self,
        epsilons: Tuple = (0.02, 0.05, 0.08, 0.12, 0.20),
    ) -> List[Dict]:
        """
        Table 4: Worst-case ε Analysis
        sweep ε → วัด ASR + Robust Accuracy + Mean L2 ต่อแต่ละ ε
        """
        section(f"TABLE 4 — ε Sweep / Worst-case Analysis [{self.ds_name}]")
        print(f"  sweep ε = {epsilons}\n")

        idx  = self._adv_eval_idx()
        X_ev = self.X_test[idx]
        y_ev = self.y_test[idx]

        sweep_results = []
        orig_eps = self.cfg.base_epsilon  # เก็บค่า epsilon เดิม

        for eps in epsilons:
            print(f"  ε={eps:.2f} ...", end=" ", flush=True)
            self.cfg.base_epsilon = eps  # เปลี่ยน ε ชั่วคราว

            t0   = time.time()
            res  = self.threat.gsga_attack(X_ev, self.rf, self.if_model)
            X_adv = res["X_adv_best"]
            rt   = time.time() - t0

            m = self._compute_adv_metrics(X_ev, X_adv, y_ev, rt, f"ε={eps}")

            # Hybrid detection rate บน adversarial
            rf_adv = self.rf.decision_feedback(X_adv)
            if_adv = self.if_model.score(X_adv)
            fused  = self.fusion.fuse(rf_adv, if_adv, X_adv)
            preds  = self.fusion.predict(fused)
            hybrid_det = float(np.mean(preds == 1))

            sweep_results.append({
                "eps":        eps,
                "ASR":        m["ASR"],
                "RobustAcc":  m["RobustAcc"],
                "MeanL2":     m["MeanL2"],
                "IF_Det":     m["IF_Det"],
                "HybridDet":  round(hybrid_det, 4),
                "Runtime(s)": m["t_total"],
            })
            print(f"ASR={m['ASR']:.4f}  RobustAcc={m['RobustAcc']:.4f}")

        self.cfg.base_epsilon = orig_eps  # คืนค่าเดิม

        # Print table
        rows = [
            [self._fmt(r["eps"],2), self._fmt(r["ASR"]), self._fmt(r["RobustAcc"]),
             self._fmt(r["MeanL2"],5), self._fmt(r["IF_Det"]),
             self._fmt(r["HybridDet"]), self._fmt(r["Runtime(s)"],2)]
            for r in sweep_results
        ]
        self._ptbl(
            ["ε","ASR","RobustAcc","MeanL2","IF_Det","HybridDet","Runtime(s)"],
            rows, col_w=[8,10,12,12,10,12,12],
        )

        # ASCII plot
        print("\n  ASR vs ε (ASCII visualization):")
        print("  " + "─" * 56)
        max_asr = max(r["ASR"] for r in sweep_results)
        for r in sweep_results:
            bar = "█" * int((r["ASR"] / (max_asr + 1e-8)) * 40)
            print(f"  ε={r['eps']:.2f} │{bar:<40}│ {r['ASR']:.4f}")
        print("  " + "─" * 56)

        worst = max(sweep_results, key=lambda r: r["ASR"])
        print(f"\n  Worst-case: ε={worst['eps']:.2f} → ASR={worst['ASR']:.4f}  "
              f"RobustAcc={worst['RobustAcc']:.4f}")
        print("  → ใส่ตารางนี้ใน §4.3 Worst-case ε Analysis\n")
        self.tables["T4"] = sweep_results
        return sweep_results

    # ─────────────────────────────────────────────────────────────────────
    # TABLE 5 — Feature Ablation
    # ─────────────────────────────────────────────────────────────────────

    def table5_feature_ablation(
        self,
        feature_counts: Tuple = (5, 10, 20),
    ) -> List[Dict]:
        """
        Table 5: Ablation study — top-k features (k = 5, 10, 20, all)
        ตอบ reviewer ที่ถามว่า "ทำไมเลือก top-5?"
        """
        section(f"TABLE 5 — Feature Ablation Study [{self.ds_name}]")

        total_f = self.X_train.shape[1]
        counts  = sorted(set(list(feature_counts) + [total_f]))
        counts  = [k for k in counts if k <= total_f]
        print(f"  ทดสอบ k = {counts}  (total features = {total_f})\n")

        results_abl = []
        orig_eps    = self.cfg.base_epsilon

        for k in counts:
            label_k = f"top-{k}" if k < total_f else f"all({k})"

            # เลือก top-k features ด้วย variance ranking
            if k < total_f:
                var_sc  = self.X_train.var(axis=0)
                top_idx = np.argsort(var_sc)[::-1][:k]
                Xtr_k   = self.X_train[:, top_idx]
                Xte_k   = self.X_test[:, top_idx]
            else:
                Xtr_k, Xte_k, top_idx = self.X_train, self.X_test, np.arange(total_f)

            # Train model ใหม่บน k features
            if LGBM_AVAILABLE:
                import lightgbm as lgb
                clf_k = lgb.LGBMClassifier(
                    n_estimators=self.cfg.lgbm_n_estimators,
                    max_depth=self.cfg.lgbm_max_depth,
                    learning_rate=self.cfg.lgbm_learning_rate,
                    num_leaves=self.cfg.lgbm_num_leaves,
                    class_weight="balanced", n_jobs=1,
                    random_state=self.cfg.random_state, verbose=-1,
                )
            else:
                clf_k = RandomForestClassifier(
                    n_estimators=self.cfg.rf_n_estimators,
                    max_depth=self.cfg.rf_max_depth,
                    class_weight="balanced", n_jobs=1,
                    random_state=self.cfg.random_state,
                )
            clf_k.fit(Xtr_k, self.y_train)

            # Wrapper
            class _W:
                def __init__(self, m):
                    self.model = m
                    self.classes_ = m.classes_
                def decision_feedback(self, X_):
                    p = self.model.predict_proba(X_)
                    cl = list(self.model.classes_)
                    return p[:, cl.index(1)] if 1 in cl else np.zeros(len(X_))
                def predict(self, X_):
                    s = self.decision_feedback(X_)
                    return (s >= 0.5).astype(int), s

            wrap_k = _W(clf_k)

            preds_k, scores_k = wrap_k.predict(Xte_k)
            f1_k  = f1_score(self.y_test, preds_k, zero_division=0)
            bal_k = balanced_accuracy_score(self.y_test, preds_k)
            mcc_k = matthews_corrcoef(self.y_test, preds_k)
            auc_k = (roc_auc_score(self.y_test, scores_k)
                     if len(np.unique(self.y_test)) >= 2 else float("nan"))

            # Mini adversarial eval (50 samples เพื่อความเร็ว)
            idx_atk = np.where(self.y_test == 1)[0][:min(50, int((self.y_test==1).sum()))]
            X_ev_k  = Xte_k[idx_atk]
            y_ev_k  = self.y_test[idx_atk]

            # Mini GSGO สำหรับ ablation
            eps_k = orig_eps
            n_s, d_s = X_ev_k.shape
            X_adv_k = X_ev_k.copy()
            for ii in range(n_s):
                x_ii = X_ev_k[ii].copy()
                pop  = np.clip(x_ii + np.random.uniform(-eps_k, eps_k, (15, d_s)), 0, 1)
                bx, bs = x_ii.copy(), wrap_k.decision_feedback(x_ii.reshape(1,-1))[0]
                for _ in range(10):
                    sc2   = wrap_k.decision_feedback(pop)
                    ib    = np.argmin(sc2)
                    if sc2[ib] < bs:
                        bs, bx = sc2[ib], pop[ib].copy()
                    r2  = np.random.rand(*pop.shape)
                    pop = np.clip(0.5*pop + 1.5*r2*(bx-pop), 0, 1)
                X_adv_k[ii] = bx

            t0   = time.time()
            pads, _ = wrap_k.predict(X_adv_k)
            rt_k = time.time() - t0

            asr_k = float(np.mean(pads == 0)) if len(pads) > 0 else 0.0
            rob_k = 1.0 - asr_k

            print(f"  k={label_k:<10}  F1={f1_k:.4f}  AUC={self._fmt(auc_k)}  "
                  f"BalAcc={bal_k:.4f}  MCC={mcc_k:.4f}  "
                  f"ASR={asr_k:.4f}  RobAcc={rob_k:.4f}")

            results_abl.append({
                "#Features": label_k,
                "k":         k,
                "F1":        round(f1_k, 4),
                "AUC":       round(auc_k, 4) if not np.isnan(auc_k) else "N/A",
                "BalAcc":    round(bal_k, 4),
                "MCC":       round(mcc_k, 4),
                "ASR":       round(asr_k, 4),
                "RobAcc":    round(rob_k, 4),
            })

        rows = [
            [r["#Features"], self._fmt(r["F1"]), str(r["AUC"]),
             self._fmt(r["BalAcc"]), self._fmt(r["MCC"]),
             self._fmt(r["ASR"]), self._fmt(r["RobAcc"])]
            for r in results_abl
        ]
        print()
        self._ptbl(
            ["#Features","F1","AUC","BalAcc","MCC","ASR↓","RobAcc↑"],
            rows, col_w=[14, 8, 8, 10, 8, 8, 10],
        )

        bf = max(results_abl, key=lambda r: float(r["F1"]) if isinstance(r["F1"], float) else 0)
        br = max(results_abl, key=lambda r: float(r["RobAcc"]) if isinstance(r["RobAcc"], float) else 0)
        print(f"  F1 สูงสุด: k={bf['k']}  |  RobAcc สูงสุด: k={br['k']}")
        print("  → ใส่ตารางนี้ใน §4.4 Feature Ablation Study\n")
        self.tables["T5"] = results_abl
        return results_abl

    # ─────────────────────────────────────────────────────────────────────
    # TABLE 6 — Cross-Dataset Comparison
    # ─────────────────────────────────────────────────────────────────────

    def table6_cross_dataset(
        self,
        t2_other: Dict,
        t3_other: Dict,
        other_name: str = "Bot-IoT",
    ):
        """
        Table 6: Cross-dataset comparison (IoT-23 vs Bot-IoT)
        t2_other = ผล table2 ของ dataset ที่ 2
        t3_other = ผล table3 ของ dataset ที่ 2 (Dict ของ attack methods)
        """
        section("TABLE 6 — Cross-Dataset Comparison")

        t2_this = self.tables.get("T2", {})
        t3_this = self.tables.get("T3", {})

        gsga_this  = t3_this.get("GSGA (ours)", {})
        gsga_other = t3_other.get("GSGA (ours)", {})

        metrics_map = [
            ("Clean F1",     "F1",        t2_this,   t2_other),
            ("ROC-AUC",      "AUC",       t2_this,   t2_other),
            ("PR-AUC",       "PR-AUC",    t2_this,   t2_other),
            ("Balanced Acc", "BalAcc",    t2_this,   t2_other),
            ("MCC",          "MCC",       t2_this,   t2_other),
            ("ASR (GSGA)",   "ASR",       gsga_this, gsga_other),
            ("Robust Acc",   "RobustAcc", gsga_this, gsga_other),
            ("Mean L2",      "MeanL2",    gsga_this, gsga_other),
            ("IF Det Rate",  "IF_Det",    gsga_this, gsga_other),
        ]

        rows = []
        for label, key, d1, d2 in metrics_map:
            v1 = d1.get(key, "N/A")
            v2 = d2.get(key, "N/A")
            try:
                delta = f"{float(v1)-float(v2):+.4f}"
            except (TypeError, ValueError):
                delta = "N/A"
            rows.append([label,
                         self._fmt(v1) if isinstance(v1, float) else str(v1),
                         self._fmt(v2) if isinstance(v2, float) else str(v2),
                         delta])

        self._ptbl(
            ["Metric", self.ds_name, other_name, f"Δ({self.ds_name}−{other_name})"],
            rows, col_w=[18, 12, 12, 18],
        )
        print(f"  Δ > 0: {self.ds_name} สูงกว่า   Δ < 0: {other_name} สูงกว่า")
        print("  → ใส่ตารางนี้ใน §4.5 Cross-Dataset Robustness Analysis\n")

    # ─────────────────────────────────────────────────────────────────────
    # TABLE 7 — Runtime Analysis
    # ─────────────────────────────────────────────────────────────────────

    def table7_runtime(self, t3_other: Dict = None, other_name: str = "Bot-IoT"):
        """
        Table 7: Runtime comparison ต่อ attack method
        ใช้ผลจาก Table 3 ที่คำนวณแล้ว
        """
        section("TABLE 7 — Runtime Analysis")

        t3_this = self.tables.get("T3", {})
        methods = ["GSGO-only", "GA-only", "DE", "CMA-ES", "GSGA (ours)"]

        rows = []
        for method in methods:
            m1 = t3_this.get(method, {})
            t1p = m1.get("t_per_sample", float("nan"))
            t1t = m1.get("t_total", float("nan"))

            if t3_other:
                m2  = t3_other.get(method, {})
                t2p = m2.get("t_per_sample", float("nan"))
                t2t = m2.get("t_total", float("nan"))
            else:
                t2p = t2t = float("nan")

            avg = float(np.nanmean([t1p, t2p]))
            if avg < 0.01:    scale = "★★★ Fast"
            elif avg < 0.05:  scale = "★★☆ Medium"
            elif avg < 0.20:  scale = "★☆☆ Slow"
            else:             scale = "☆☆☆ V.Slow"

            ours = " ←" if "ours" in method else ""
            rows.append([
                method + ours,
                self._fmt(t1p, 5), self._fmt(t1t, 2),
                self._fmt(t2p, 5) if t3_other else "N/A",
                self._fmt(t2t, 2) if t3_other else "N/A",
                scale,
            ])

        h2 = f"{other_name} t/s" if t3_other else "Dataset2 t/s"
        h4 = f"{other_name} Total" if t3_other else "Dataset2 Total"
        self._ptbl(
            ["Method", f"{self.ds_name} t/s", f"{self.ds_name} Total",
             h2, h4, "Scalability"],
            rows, col_w=[18, 14, 14, 14, 14, 14],
        )
        print("  ← = งานเรา (GSGA)   t/s = เวลาต่อ sample (วินาที)")
        print("  → ใส่ตารางนี้ใน §4.6 Computational Cost Analysis\n")

    # ─────────────────────────────────────────────────────────────────────
    # TABLE 8 — Statistical Significance
    # ─────────────────────────────────────────────────────────────────────

    def table8_statistical_significance(self, t3_other: Dict = None, other_name: str = "Bot-IoT"):
        """
        Table 8: Wilcoxon signed-rank test
        เปรียบ GSGA vs baselines (per-sample score reduction)
        ตอบ reviewer ที่บอกว่า "มี Wilcoxon แต่ไม่มี p-value"
        """
        section("TABLE 8 — Statistical Significance (Wilcoxon signed-rank test)")
        print("  Hypothesis: GSGA ลด detection score ได้มากกว่า baseline (one-sided)\n")

        t3_this = self.tables.get("T3", {})
        all_rows = []

        for ds_label, t3_res in [(self.ds_name, t3_this),
                                  (other_name, t3_other) if t3_other else (None, None)]:
            if ds_label is None or t3_res is None:
                continue

            gsga = t3_res.get("GSGA (ours)", {})
            s_orig_g = gsga.get("_s_orig")
            s_adv_g  = gsga.get("_s_adv")
            if s_orig_g is None or s_adv_g is None:
                continue
            sr_gsga = s_orig_g - s_adv_g  # score reduction GSGA

            for base_name in ["GSGO-only", "GA-only", "DE", "CMA-ES"]:
                base = t3_res.get(base_name, {})
                s_ob = base.get("_s_orig")
                s_ab = base.get("_s_adv")
                if s_ob is None or s_ab is None:
                    continue
                sr_base = s_ob - s_ab  # score reduction baseline

                min_len = min(len(sr_gsga), len(sr_base))
                s1, s2  = sr_gsga[:min_len], sr_base[:min_len]

                try:
                    diff = s1 - s2
                    if np.all(diff == 0):
                        stat, pval = float("nan"), 1.0
                    else:
                        stat, pval = wilcoxon(s1, s2, alternative="greater")
                    sig  = "✓ p<0.05" if pval < 0.05 else "✗ p≥0.05"
                    pstr = f"{pval:.4f}" if pval >= 0.0001 else "<0.0001"
                    all_rows.append([
                        ds_label,
                        f"GSGA vs {base_name}",
                        f"{stat:.2f}" if not np.isnan(stat) else "N/A",
                        pstr,
                        sig,
                    ])
                except Exception as e:
                    all_rows.append([ds_label, f"GSGA vs {base_name}", "N/A", "N/A", str(e)])

        if all_rows:
            self._ptbl(
                ["Dataset", "Comparison", "W-stat", "p-value", "Significant"],
                all_rows, col_w=[12, 22, 10, 12, 14],
            )
            print("  ✓ = GSGA significantly better than baseline (p < 0.05)")
            sig_count = sum(1 for r in all_rows if "✓" in r[-1])
            print(f"  ผล: {sig_count}/{len(all_rows)} comparisons significant")
            print("  → ใส่ตารางนี้ใน §4.7 Statistical Analysis\n")
        else:
            print("  [INFO] ไม่สามารถคำนวณ Wilcoxon ได้")
            print("         ต้องรัน Table 3 ก่อน (ต้องมี per-sample scores)\n")

        self.tables["T8"] = all_rows

    # ─────────────────────────────────────────────────────────────────────
    # RUN ALL TABLES
    # ─────────────────────────────────────────────────────────────────────

    def run_all(
        self,
        epsilons: Tuple = (0.02, 0.05, 0.08, 0.12, 0.20),
        feature_counts: Tuple = (5, 10, 20),
        extra_stats: Dict = None,
        other_gen: "PaperTablesGenerator" = None,
        tables: List[int] = None,
    ):
        """
        รันทุกตารางตามลำดับ
        other_gen = PaperTablesGenerator ของ dataset ที่ 2 (สำหรับ Table 6, 7, 8)
        tables    = [1,2,3,...] ถ้าต้องการรันเฉพาะบาง table
        """
        run = set(tables) if tables else set(range(1, 9))

        section("PAPER TABLES GENERATOR — START")
        print(f"  Dataset: {self.ds_name}   n_adv={self.n_adv}   ε={self.cfg.base_epsilon}")
        print(f"  Tables ที่จะรัน: {sorted(run)}\n")

        if 1 in run:
            self.table1_dataset_stats(extra_stats)
        if 2 in run:
            self.table2_baseline_performance()
        if 3 in run:
            self.table3_attack_comparison()
        if 4 in run:
            self.table4_epsilon_sweep(epsilons)
        if 5 in run:
            self.table5_feature_ablation(feature_counts)

        # Table 6, 7, 8 ต้องการ other_gen
        if other_gen is not None:
            # รัน Table 2 + 3 ของ dataset ที่ 2 ก่อน (ถ้ายังไม่มี)
            if 6 in run or 7 in run or 8 in run:
                if "T2" not in other_gen.tables and 2 in run:
                    other_gen.table2_baseline_performance()
                if "T3" not in other_gen.tables and 3 in run:
                    other_gen.table3_attack_comparison()

            t3_other = other_gen.tables.get("T3", {})

            if 6 in run:
                self.table6_cross_dataset(
                    other_gen.tables.get("T2", {}),
                    t3_other,
                    other_name=other_gen.ds_name,
                )
            if 7 in run:
                self.table7_runtime(t3_other, other_name=other_gen.ds_name)
            if 8 in run:
                self.table8_statistical_significance(t3_other, other_name=other_gen.ds_name)
        else:
            if 6 in run or 7 in run or 8 in run:
                # รันเดี่ยว — ไม่มี cross-dataset
                if 7 in run:
                    self.table7_runtime()
                if 8 in run:
                    self.table8_statistical_significance()

        section("PAPER TABLES GENERATOR — DONE")
        print(f"  ✓ Tables สำเร็จ: {sorted(self.tables.keys())}")
        print(f"  ✓ Dataset: {self.ds_name}")
        if other_gen:
            print(f"  ✓ Cross-dataset: {other_gen.ds_name}")
        print()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print(BANNER)

    # ── Argument Parsing ──────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description="Adversarial IoT IDS — Full Pipeline")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--csv", type=str, default="3333.csv", help="Path to CSV file")
    parser.add_argument("--generate", action="store_true", help="สร้าง 3333.csv ใหม่")
    parser.add_argument("--label", type=str, default="label", help="ชื่อ column label (0/1)")
    parser.add_argument("--max-iter", type=int, default=3, help="จำนวน hardening iterations")
    parser.add_argument("--epsilon", type=float, default=0.08, help="Perturbation budget ε")
    parser.add_argument("--samples", type=int, default=200,
                        help="จำนวน test samples ที่ใช้ adversarial eval (เพื่อความเร็ว)")
    # ── Paper Tables arguments (ใหม่) ─────────────────────────────────────
    parser.add_argument("--paper-tables", action="store_true",
                        help="สร้างตาราง 8 ตารางสำหรับ paper (Table 1-8)")
    parser.add_argument("--tables", nargs="+", type=int, default=None,
                        help="เลือก Table ที่ต้องการ (1-8) default=ทั้งหมด เช่น --tables 1 2 5")
    parser.add_argument("--csv2", type=str, default=None,
                        help="CSV ไฟล์ที่ 2 สำหรับ cross-dataset (เช่น botiot.csv)")
    parser.add_argument("--label2", type=str, default=None,
                        help="ชื่อ label column ของ CSV ไฟล์ที่ 2 (ถ้าต่างจาก --label)")
    parser.add_argument("--dataset-name", type=str, default="IoT-23",
                        help="ชื่อ dataset หลัก (default: IoT-23)")
    parser.add_argument("--dataset2-name", type=str, default="Bot-IoT",
                        help="ชื่อ dataset ที่ 2 (default: Bot-IoT)")
    parser.add_argument("--adv-samples", type=int, default=100,
                        help="จำนวน samples สำหรับ adversarial eval ใน paper tables (default: 100)")
    # ── PCAP arguments ────────────────────────────────────────────────────
    parser.add_argument("--pcap", type=str, default=None,
                        help="Path to .pcap file (แทน --csv)")
    parser.add_argument("--pcap-label", type=int, default=-1,
                        help="Label สำหรับ pcap เดียว: 0=benign, 1=attack")
    parser.add_argument("--pcap-benign", type=str, default=None,
                        help="Path to benign .pcap (ใช้คู่กับ --pcap-attack)")
    parser.add_argument("--pcap-attack", type=str, default=None,
                        help="Path to attack .pcap (ใช้คู่กับ --pcap-benign)")
    parser.add_argument("--pcap-save-csv", type=str, default=None,
                        help="บันทึก flow features เป็น CSV (optional)")
    parser.add_argument("--pcap-max-packets", type=int, default=0,
                        help="จำกัดจำนวน packets ที่อ่าน (0=ไม่จำกัด)")
    args = parser.parse_args()
    CFG.random_state = args.seed
    np.random.seed(args.seed)

    CFG.csv_path = args.csv
    CFG.label_column = args.label
    CFG.max_iterations = args.max_iter
    CFG.base_epsilon = args.epsilon

    t_start = time.time()

    # ── Step 1: Load data (PCAP หรือ CSV) ───────────────────────────────────
    pcap_loader = PcapLoader()

    if args.pcap_benign and args.pcap_attack:
        # โหมด: 2 pcap (benign + attack)
        section("BLOCK 1 — LOAD PCAP (benign + attack)")
        df = pcap_loader.load_multiple([
            (args.pcap_benign, 0),
            (args.pcap_attack, 1),
        ])
        if args.pcap_save_csv:
            pcap_loader.save_to_csv(df, args.pcap_save_csv)
        CFG.label_column = "label"

    elif args.pcap:
        # โหมด: pcap ไฟล์เดียว (ต้องระบุ label)
        section("BLOCK 1 — LOAD PCAP (single file)")
        df = pcap_loader.load(
            args.pcap,
            label=args.pcap_label,
            max_packets=args.pcap_max_packets,
        )
        if args.pcap_save_csv:
            pcap_loader.save_to_csv(df, args.pcap_save_csv)
        CFG.label_column = "label"

    else:
        # โหมด: CSV (default)
        if args.generate or not os.path.exists(CFG.csv_path):
            generate_iot_csv(CFG.csv_path)

    # ── Step 2: Preprocessing ─────────────────────────────────────────────
    prep = DataPreprocessor(CFG)
    if args.pcap or (args.pcap_benign and args.pcap_attack):
        # มาจาก pcap แล้ว → df พร้อมแล้ว
        section("BLOCK 1-2 — DATA PREPROCESSING (from PCAP)")
        log("LOAD", f"PCAP → DataFrame shape={df.shape}  label_col='{CFG.label_column}'")
    else:
        df = prep.load_csv(CFG.csv_path)
    X, y = prep.fit_transform(df)
    X_train, X_test, y_train, y_test = prep.split(X, y)

    # ── Step 3: Train Primary RF Model ───────────────────────────────────
    rf_model = PrimaryDetectionModel(CFG)
    rf_model.fit(X_train, y_train)

    # Baseline evaluation before hardening
    preds_base, scores_base = rf_model.predict(X_test)
    f1_base = f1_score(y_test, preds_base)
    auc_base = roc_auc_score(y_test, scores_base)
    log("RF", f"Baseline Test  F1={f1_base:.4f}  AUC={auc_base:.4f}")

    # ── Step 4: Train Auxiliary IF Model ─────────────────────────────────
    if_model = AuxiliaryAnomalyModel(CFG)
    if_model.fit(X_train)

    # ── Step 5: Hybrid Fusion + Oracle ───────────────────────────────────
    fusion = HybridDecisionFusionModule(CFG)
    fusion.fit_oracle(X_train, y_train)

    # ── Step 6: Setup Threat Model ───────────────────────────────────────
    threat = GrayBoxThreatModel(CFG)

    # ── Step 7: Adversarial Eval subset (ลดเวลา) ─────────────────────────
    n_adv = min(args.samples, len(X_test))
    idx = np.random.RandomState(CFG.random_state).choice(len(X_test), n_adv, replace=False)
    X_adv_eval = X_test[idx]
    y_adv_eval = y_test[idx]
    log("LOOP", f"Adversarial evaluation on {n_adv} samples (subset of {len(X_test)} test samples)")

    # ── Step 8: Decision Loop ─────────────────────────────────────────────
    loop = DecisionLoop(CFG, rf_model, if_model, threat, fusion)
    loop_results = loop.run(X_adv_eval, y_adv_eval, prep)

    # ── Step 8b: Model Comparison Benchmark ──────────────────────────────
    benchmark = ModelComparisonBenchmark(
        cfg=CFG,
        rf_model=rf_model,
        if_model=if_model,
        fusion=fusion,
        threat=threat,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        n_adv_samples=min(args.samples, len(X_test)),
    )
    comparison_results = benchmark.run(loop_results)

    # ── Step 9: Final Output ─────────────────────────────────────────────
    final = FinalOutput(CFG)
    final_result = final.run(X_test, y_test, rf_model, if_model, fusion, prep.feature_names)

    # ── Step 10: Paper Tables (ใหม่ — รันเมื่อใช้ --paper-tables) ────────
    if args.paper_tables:
        section("STEP 10 — PAPER TABLES GENERATOR")

        # สร้าง generator สำหรับ dataset หลัก
        gen1 = PaperTablesGenerator(
            cfg         = CFG,
            rf_model    = rf_model,
            if_model    = if_model,
            fusion      = fusion,
            threat      = threat,
            prep        = prep,
            X_train     = X_train,
            X_test      = X_test,
            y_train     = y_train,
            y_test      = y_test,
            dataset_name= args.dataset_name,
            n_adv_samples = args.adv_samples,
        )

        gen2 = None
        if args.csv2:
            # โหลด dataset ที่ 2 (cross-dataset)
            label2 = args.label2 or args.label
            log("TABLES", f"Loading dataset 2: {args.csv2}  label='{label2}'")
            CFG2          = Config()
            CFG2.csv_path = args.csv2
            CFG2.label_column = label2

            prep2 = DataPreprocessor(CFG2)
            df2   = prep2.load_csv(args.csv2)
            X2, y2 = prep2.fit_transform(df2)
            X_train2, X_test2, y_train2, y_test2 = prep2.split(X2, y2)

            # Train model สำหรับ dataset 2
            log("TABLES", f"Training models for {args.dataset2_name}...")
            rf2 = PrimaryDetectionModel(CFG2); rf2.fit(X_train2, y_train2)
            if2_m = AuxiliaryAnomalyModel(CFG2); if2_m.fit(X_train2)
            fusion2 = HybridDecisionFusionModule(CFG2); fusion2.fit_oracle(X_train2, y_train2)
            threat2 = GrayBoxThreatModel(CFG2)

            gen2 = PaperTablesGenerator(
                cfg          = CFG2,
                rf_model     = rf2,
                if_model     = if2_m,
                fusion       = fusion2,
                threat       = threat2,
                prep         = prep2,
                X_train      = X_train2,
                X_test       = X_test2,
                y_train      = y_train2,
                y_test       = y_test2,
                dataset_name = args.dataset2_name,
                n_adv_samples = args.adv_samples,
            )
            log("TABLES", f"Dataset 2 ready: {args.dataset2_name} — {len(X2)} samples")

        # สถิติ dataset ที่ 2 สำหรับ Table 1
        extra_stats = None
        if gen2 is not None:
            extra_stats = {
                gen2.ds_name: {
                    "n_benign":  int((gen2.y_train==0).sum()+(gen2.y_test==0).sum()),
                    "n_attack":  int((gen2.y_train==1).sum()+(gen2.y_test==1).sum()),
                    "n_total":   len(gen2.y_train)+len(gen2.y_test),
                    "n_features": len(gen2.feature_names),
                }
            }

        # รันทุก Table
        gen1.run_all(
            epsilons      = (0.02, 0.05, 0.08, 0.12, 0.20),
            feature_counts= (5, 10, 20),
            extra_stats   = extra_stats,
            other_gen     = gen2,
            tables        = args.tables,
        )

    # ── Summary ───────────────────────────────────────────────────────────
    section("SUMMARY")
    total_time = time.time() - t_start

    print(f"\n  Pipeline: {'─'*48}")
    print(f"  CSV file         : {CFG.csv_path}")
    print(f"  Total samples    : {len(X)}  (train={len(X_train)}, test={len(X_test)})")
    print(f"  Features         : {len(prep.feature_names)}")
    print(f"  Hardening rounds : {len(loop_results)}")
    print(f"  Total runtime    : {total_time:.2f}s")
    print(f"\n  Results: {'─'*49}")
    print(f"  AUC-ROC          : {final_result['auc']}")
    print(f"  F1-Score         : {final_result['f1']}")
    print(f"  Attack detected  : {final_result['n_attack']}")
    print(f"  Benign           : {final_result['n_benign']}")
    cm = final_result["confusion_matrix"]
    print(f"  TP={cm['TP']}  TN={cm['TN']}  FP={cm['FP']}  FN={cm['FN']}")

    print(f"\n  New Ideas v2: {'─'*44}")
    model_name = "LightGBM" if LGBM_AVAILABLE else "RandomForest (fallback)"
    print(f"  ✓ Primary Model       : {model_name} (แทน RF)")
    print(f"  ✓ Oracle              : LightGBM (แทน sklearn GBM)")
    print(f"  ✓ GSGA Hybrid Attack  : GSGO→GA pipeline (ไม่แข่งกัน)")
    print(f"  ✓ Per-sample selection: เลือกดีที่สุดจาก GSGO vs GA ต่อตัว")
    print(f"  ✓ Replay Buffer ทั้งหมด: GSGO+GA pool ({CFG.replay_buffer_size} samples)")
    print(f"  ✓ IF score normalize  : scale fix ก่อน fusion")
    print(f"  ✓ ลบ Unnamed:0        : data leakage fix")
    print(f"  ✓ Adaptive ε          : perturbation budget per sample")
    print(f"  ✓ Early-Exit          : {CFG.early_exit_confidence:.0%} confidence threshold")
    print(f"  ✓ Feature Drift       : KS-test, p<{CFG.drift_pvalue}")
    if TORCH_AVAILABLE and CFG.dl_feature_selection:
        print(f"  ✓ DL Feature Selection: Attention Autoencoder  top-k={CFG.dl_top_k_features}")
    else:
        print(f"  ✗ DL Feature Selection: ปิดอยู่ (ติดตั้ง torch เพื่อเปิดใช้)")
    if SHAP_AVAILABLE:
        print(f"  ✓ SHAP Importance     : explainability")

    # ── Model Comparison Summary ──────────────────────────────────────────
    if comparison_results:
        print(f"\n  Model Comparison (ASR↓ / DecRate / AUC↑ / F1↑): {'─'*10}")
        variant_order = [
            "LightGBM Only",
            "Hybrid (LGBM+IF)",
            "Hybrid+OnlineRetrain",
            "Full (LGBM+IF+GSGA)",
        ]
        for i, v in enumerate(variant_order):
            if v not in comparison_results:
                continue
            m = comparison_results[v]
            asr_str = f"{m['ASR']:.4f}" if not (isinstance(m['ASR'], float) and m['ASR'] != m['ASR']) else "N/A "
            auc_str = f"{m['AUC']:.4f}" if not (isinstance(m['AUC'], float) and m['AUC'] != m['AUC']) else "N/A "
            print(f"  {i+1}. {v:<28} ASR={asr_str}  DecRate={m['DecisionRate']:.4f}  AUC={auc_str}  F1={m['F1']:.4f}")

    if loop_results:
        print(f"\n  GSGA Hardening Loop: {'─'*37}")
        for r in loop_results:
            gm = r.get("gsga_metrics", {})
            ar = r.get("asr_result", {})
            print(f"  Round {r['iteration']}: algorithm=GSGA  "
                  f"ASR={r['asr']:.4f}  "
                  f"HybridDetRate={r['hybrid_detection_rate_on_adv']:.4f}  "
                  f"anomaly={r['mean_anomaly_score']:.4f}")
            if gm:
                print(f"         GSGO_L2={gm.get('GSGO_L2',0):.5f}  "
                      f"GA_L2={gm.get('GA_L2',0):.5f}  "
                      f"GSGA_L2={gm.get('GSGA_L2',0):.5f}")
                print(f"         GSGO_won={gm.get('n_gsgo_won',0)}  "
                      f"GA_won={gm.get('n_ga_won',0)}  "
                      f"Runtime={gm.get('total_runtime_sec',0):.2f}s")

    print(f"\n{'═'*62}")
    print(f"  Pipeline complete in {total_time:.2f}s")
    print(f"{'═'*62}\n")

    return final_result


if __name__ == "__main__":
    # Windows requires this guard เพื่อป้องกัน joblib/multiprocessing spawn loop
    import multiprocessing
    multiprocessing.freeze_support()
    main()