import hashlib
import os
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data_raw"

DROP_METADATA_COLS = {
    "unnamed: 0",
    "flow id",
    "source ip",
    "src ip",
    "source port",
    "src port",
    "destination ip",
    "dst ip",
    "destination port",
    "dst port",
    "protocol",
    "timestamp",
    "simillarhttp",
    "inbound",
    "fwd header length.1",
}

TCP_LAB_FINGERPRINT_COLS = {
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "min_seg_size_forward",
}

ALIAS_2018_TO_2017 = {
    "Tot Fwd Pkts": "Total Fwd Packets",
    "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets",
    "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s",
    "Fwd IAT Tot": "Fwd IAT Total",
    "Bwd IAT Tot": "Bwd IAT Total",
    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s",
    "Pkt Len Min": "Min Packet Length",
    "Pkt Len Max": "Max Packet Length",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    "FIN Flag Cnt": "FIN Flag Count",
    "SYN Flag Cnt": "SYN Flag Count",
    "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count",
    "ACK Flag Cnt": "ACK Flag Count",
    "URG Flag Cnt": "URG Flag Count",
    "ECE Flag Cnt": "ECE Flag Count",
    "Pkt Size Avg": "Average Packet Size",
    "Fwd Seg Size Avg": "Avg Fwd Segment Size",
    "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Fwd Byts/b Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Pkts/b Avg": "Fwd Avg Packets/Bulk",
    "Fwd Blk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Byts/b Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Pkts/b Avg": "Bwd Avg Packets/Bulk",
    "Bwd Blk Rate Avg": "Bwd Avg Bulk Rate",
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "Init_Win_bytes_forward",
    "Init Bwd Win Byts": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
}


def load_canonical_csv(csv_path, canonical_features=None):
    head = pd.read_csv(csv_path, nrows=0)
    orig_cols = list(head.columns)
    stripped_cols = [str(c).strip() for c in orig_cols]

    seen = set()
    use_indices = []
    feature_names = []
    label_idx = None

    for idx, col_raw in enumerate(stripped_cols):
        canon = ALIAS_2018_TO_2017.get(col_raw, col_raw)
        low = canon.lower()
        if low == "label":
            label_idx = idx
            continue
        if low in DROP_METADATA_COLS or canon in TCP_LAB_FINGERPRINT_COLS or canon in seen:
            continue
        seen.add(canon)
        use_indices.append(idx)
        feature_names.append(canon)

    assert label_idx is not None, f"Missing Label column in {csv_path}"
    assert len(feature_names) == 73, f"Expected 73 clean features in {csv_path}, got {len(feature_names)}"
    if canonical_features is not None:
        assert feature_names == list(canonical_features), f"Feature mismatch in {csv_path}"

    na_tokens = ["Infinity", "inf", "-Infinity", "-inf", "NaN", "nan", ""] + stripped_cols
    df = pd.read_csv(csv_path, usecols=use_indices + [label_idx], na_values=na_tokens, low_memory=False)
    rename_map = {orig_cols[i]: ("Label" if i == label_idx else ALIAS_2018_TO_2017.get(stripped_cols[i], stripped_cols[i])) for i in (use_indices + [label_idx])}
    df.rename(columns=rename_map, inplace=True)

    y_str = df["Label"].astype(str).str.strip()
    X_df = df[feature_names].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid_mask = (~X_df.isna().any(axis=1)) & (y_str.str.lower() != "label") & (y_str != "nan") & (y_str != "")

    X = X_df.loc[valid_mask].to_numpy(dtype=np.float32)
    labels = y_str.loc[valid_mask].to_numpy()
    return X, labels, feature_names


def _cap_chronological(X, max_rows):
    if len(X) <= max_rows:
        return X
    idx = np.linspace(0, len(X) - 1, int(max_rows), dtype=int)
    return X[idx]


def _split_chronological(X, first_ratio):
    cut = int(len(X) * float(first_ratio))
    return X[:cut], X[cut:]


def _collect_class_splits(X, labels, class_caps, first_ratio, benign_name):
    first_X, first_y = [], []
    second_X, second_y = [], []
    for cls_name, cap in class_caps.items():
        if cls_name.lower() == benign_name.lower():
            mask = np.char.lower(labels.astype(str)) == benign_name.lower()
            y_val = 0
        else:
            mask = labels == cls_name
            y_val = 1
        X_cls = X[mask]
        if cap is not None:
            X_cls = _cap_chronological(X_cls, cap)
        if len(X_cls) == 0:
            continue
        p1, p2 = _split_chronological(X_cls, first_ratio)
        if len(p1) > 0:
            first_X.append(p1)
            first_y.append(np.full(len(p1), y_val, dtype=int))
        if len(p2) > 0:
            second_X.append(p2)
            second_y.append(np.full(len(p2), y_val, dtype=int))
    return first_X, first_y, second_X, second_y


def _merge_parts(X_parts, y_parts):
    return np.vstack(X_parts), np.concatenate(y_parts)


def _row_hashes(X):
    rounded = np.round(X, 4).astype(np.float32)
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in rounded]


def _dedup_split(X, y, seen_hashes):
    hashes = _row_hashes(X)
    keep_idx = []
    for i, h in enumerate(hashes):
        if h not in seen_hashes:
            seen_hashes.add(h)
            keep_idx.append(i)
    idx = np.asarray(keep_idx, dtype=int)
    dropped = int(len(X) - len(idx))
    return X[idx], y[idx], hashes, dropped


def load_all_datasets(data_dir=DEFAULT_DATA_DIR):
    data_dir = str(data_dir)

    X17w, y17w, feat = load_canonical_csv(os.path.join(data_dir, "CIC_IDS2017_Wednesday_DoS.csv"))
    X17f, y17f, _ = load_canonical_csv(os.path.join(data_dir, "CIC_IDS2017_Friday_DDoS.csv"), feat)

    tr_X_17, tr_y_17, va_X_17, va_y_17 = _collect_class_splits(
        X17w,
        y17w,
        {
            "BENIGN": 12500,
            "DoS Hulk": 6000,
            "DoS GoldenEye": 6000,
            "DoS slowloris": 6000,
            "DoS Slowhttptest": 6000,
        },
        first_ratio=0.80,
        benign_name="BENIGN",
    )
    tr_X_17f, tr_y_17f, va_X_17f, va_y_17f = _collect_class_splits(
        X17f,
        y17f,
        {"BENIGN": 12500, "DDoS": 6000},
        first_ratio=0.80,
        benign_name="BENIGN",
    )
    X17_tr, y17_tr = _merge_parts(tr_X_17 + tr_X_17f, tr_y_17 + tr_y_17f)
    X17_va, y17_va = _merge_parts(va_X_17 + va_X_17f, va_y_17 + va_y_17f)


    X18f, y18f, _ = load_canonical_csv(os.path.join(data_dir, "CSE_CIC_IDS2018_Friday_DoS.csv"), feat)
    X18t, y18t, _ = load_canonical_csv(os.path.join(data_dir, "CSE_CIC_IDS2018_Thursday_DoS.csv"), feat)

    w1_X_18f, w1_y_18f, w2_X_18f, w2_y_18f = _collect_class_splits(
        X18f,
        y18f,
        {"Benign": 10000, "DoS attacks-Hulk": 6000, "DoS attacks-SlowHTTPTest": 6000},
        first_ratio=0.50,
        benign_name="Benign",
    )
    w1_X_18t, w1_y_18t, w2_X_18t, w2_y_18t = _collect_class_splits(
        X18t,
        y18t,
        {"Benign": 10000, "DoS attacks-GoldenEye": 6000, "DoS attacks-Slowloris": 6000},
        first_ratio=0.50,
        benign_name="Benign",
    )
    X18_w1, y18_w1 = _merge_parts(w1_X_18f + w1_X_18t, w1_y_18f + w1_y_18t)
    X18_w2, y18_w2 = _merge_parts(w2_X_18f + w2_X_18t, w2_y_18f + w2_y_18t)


    X19u, y19u, _ = load_canonical_csv(os.path.join(data_dir, "CIC_DDoS2019_0112_UDPLag.csv"), feat)
    X19p, y19p, _ = load_canonical_csv(os.path.join(data_dir, "CIC_DDoS2019_Portmap.csv"), feat)

    w1_X_19u, w1_y_19u, w2_X_19u, w2_y_19u = _collect_class_splits(
        X19u,
        y19u,
        {"BENIGN": None, "UDP-lag": 12000, "WebDDoS": None},
        first_ratio=0.50,
        benign_name="BENIGN",
    )
    w1_X_19p, w1_y_19p, w2_X_19p, w2_y_19p = _collect_class_splits(
        X19p,
        y19p,
        {"BENIGN": None, "Portmap": 12000},
        first_ratio=0.50,
        benign_name="BENIGN",
    )
    X19_w1, y19_w1 = _merge_parts(w1_X_19u + w1_X_19p, w1_y_19u + w1_y_19p)
    X19_w2, y19_w2 = _merge_parts(w2_X_19u + w2_X_19p, w2_y_19u + w2_y_19p)


    seen_hashes = set()
    splits = [
        ("train_2017", X17_tr, y17_tr),
        ("val_2017", X17_va, y17_va),
        ("2018_wave1", X18_w1, y18_w1),
        ("2018_wave2", X18_w2, y18_w2),
        ("2019_wave1", X19_w1, y19_w1),
        ("2019_wave2", X19_w2, y19_w2),
    ]

    cleaned = {}
    hash_sets = {}
    dropped_counts = {}
    for name, X_sp, y_sp in splits:
        Xc, yc, _, dropped = _dedup_split(X_sp, y_sp, seen_hashes)
        cleaned[name] = (Xc, yc)
        hash_sets[name] = set(_row_hashes(Xc))
        dropped_counts[name] = dropped

    split_names = [s[0] for s in splits]
    pairwise_overlaps = {}
    max_overlap = 0
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            ov = len(hash_sets[a] & hash_sets[b])
            pairwise_overlaps[f"{a}__vs__{b}"] = ov
            max_overlap = max(max_overlap, ov)
    assert max_overlap == 0, f"Cross-split hash overlap detected: {pairwise_overlaps}"

    audit = {
        "feature_count": len(feat),
        "dropped_tcp_lab_fingerprints": sorted(TCP_LAB_FINGERPRINT_COLS),
        "split_counts": {
            k: {
                "total": int(len(v[1])),
                "benign": int(np.sum(v[1] == 0)),
                "attack": int(np.sum(v[1] == 1)),
                "dropped_duplicates": int(dropped_counts[k]),
            }
            for k, v in cleaned.items()
        },
        "max_cross_split_hash_overlap": int(max_overlap),
        "pairwise_overlaps": pairwise_overlaps,
    }

    return {
        "feature_names": feat,
        "train_2017": cleaned["train_2017"],
        "val_2017": cleaned["val_2017"],
        "2018_wave1": cleaned["2018_wave1"],
        "2018_wave2": cleaned["2018_wave2"],
        "2019_wave1": cleaned["2019_wave1"],
        "2019_wave2": cleaned["2019_wave2"],
        "audit": audit,
    }
