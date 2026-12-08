"""
Production-Matched Causal PVC Beat Classifier Training & Export
================================================================
Trains and validates a causal, bandpass-matched Normal (N) vs. PVC (V)
beat classifier on MITBIH.zip using the exact same preprocessing and
QRS peak-centering used at runtime on the Raspberry Pi.

Strict anti-leakage rules:
- Same patient-grouped split as pvc_beat_prototype.py (records 201 & 202
  co-partitioned in Validation; zero patient overlap across Train/Val/Test).
- StandardScaler fitted strictly on Training beats.
- Operating threshold selected strictly on Validation beats for high precision
  (minimizing false PVC alarms on clean Normal Sinus Rhythm).
- Held-out Test patients evaluated once as a frozen final check.
- Exported to pure NumPy weights at models/pvc_beat_lr.npz (zero sklearn on Pi).
"""
from __future__ import annotations

import collections
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ecg_edge.preprocessing import condition
from ecg_edge.screeners import (
    POST_BEAT_SAMPLES as POST_SAMPLES,
    PRE_BEAT_SAMPLES as PRE_SAMPLES,
    detect_qrs_peaks as detect_qrs_peaks_abs,
    extract_causal_beat_features,
)
from training.research.pvc_beat_prototype import (
    MITBIH_ZIP,
    SUBJECT_GROUPS,
    TARGET_FS,
    create_patient_stratified_split,
)

OUT_NPZ = PROJECT_ROOT / "models" / "pvc_beat_lr.npz"
OUT_REPORT = Path(__file__).resolve().parent / "pvc_edge_validation_metrics.json"


def load_record_causal_beats(zip_ref: zipfile.ZipFile, record_id: str) -> List[Dict[str, float]]:
    csv_name = f"{record_id}.csv"
    ann_name = f"{record_id}annotations.txt"
    with zip_ref.open(csv_name) as f:
        df_csv = pd.read_csv(f)
    mlii_cols = [c for c in df_csv.columns if "MLII" in c]
    if not mlii_cols:
        return []

    raw_sig = df_csv[mlii_cols[0]].values.astype(np.float64)
    calib_sig = (raw_sig - 1024.0) / 200.0
    # Match production conditioning (50 Hz notch + 0.5-40 Hz bandpass)
    filt_sig = condition(calib_sig - np.median(calib_sig))

    with zip_ref.open(ann_name) as f:
        ann_lines = f.read().decode("utf-8", errors="replace").splitlines()

    ann_samples: List[int] = []
    ann_syms: List[str] = []
    for line in ann_lines[1:]:
        parts = line.split()
        if len(parts) >= 3:
            try:
                ann_samples.append(int(parts[1]))
                ann_syms.append(parts[2])
            except ValueError:
                pass
    if len(ann_samples) < 3:
        return []

    ann_arr = np.asarray(ann_samples, dtype=np.int64)
    det_peaks = detect_qrs_peaks_abs(filt_sig, fs=TARGET_FS)
    if len(det_peaks) < 2:
        return []

    # Causal rolling median RR over recent detected beats
    tol = int(0.075 * TARGET_FS)  # +/- 75 ms match tolerance
    rows: List[Dict[str, float]] = []
    recent_rrs: List[float] = []
    for i, pk in enumerate(det_peaks):
        if pk < PRE_SAMPLES or pk + POST_SAMPLES > len(filt_sig):
            continue
        nearest_idx = int(np.argmin(np.abs(ann_arr - pk)))
        if abs(int(ann_arr[nearest_idx]) - pk) > tol:
            continue
        sym = ann_syms[nearest_idx]
        if sym not in ("N", "V"):
            continue

        if i > 0:
            pre_rr = (pk - det_peaks[i - 1]) / TARGET_FS
            recent_rrs.append(pre_rr)
            if len(recent_rrs) > 8:
                recent_rrs.pop(0)
        else:
            pre_rr = 0.833

        med_rr = float(np.median(recent_rrs)) if recent_rrs else 0.833
        win = filt_sig[pk - PRE_SAMPLES : pk + POST_SAMPLES]
        feats = extract_causal_beat_features(win, pre_rr, med_rr)
        feats["record_id"] = record_id
        feats["label"] = 1 if sym == "V" else 0
        rows.append(feats)
    return rows


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> Dict[str, float]:
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
    f1 = float(2 * prec * sens / (prec + sens)) if (prec + sens) else 0.0
    bal = float(balanced_accuracy_score(y_true, y_pred))
    return {
        "threshold": round(thr, 3),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(bal, 4),
    }


def main() -> int:
    print("Auditing MITBIH.zip and building patient-disjoint splits...")
    rec_v_counts = {}
    with zipfile.ZipFile(MITBIH_ZIP) as z:
        for fname in z.namelist():
            if fname.endswith("annotations.txt") and "/" not in fname:
                rec = fname.replace("annotations.txt", "")
                content = z.read(fname).decode("utf-8", errors="replace")
                rec_v_counts[rec] = sum(
                    1 for line in content.splitlines()[1:]
                    if len(line.split()) >= 3 and line.split()[2] == "V"
                )

    train_recs, val_recs, test_recs = create_patient_stratified_split(rec_v_counts, seed=42)
    assert set(train_recs).isdisjoint(val_recs)
    assert set(train_recs).isdisjoint(test_recs)
    assert set(val_recs).isdisjoint(test_recs)
    print(f"Splits: train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")

    data = {"train": [], "val": [], "test": []}
    with zipfile.ZipFile(MITBIH_ZIP) as z:
        for name, recs in [("train", train_recs), ("val", val_recs), ("test", test_recs)]:
            for rec in recs:
                data[name].extend(load_record_causal_beats(z, rec))

    df_tr = pd.DataFrame(data["train"])
    df_va = pd.DataFrame(data["val"])
    df_te = pd.DataFrame(data["test"])
    feat_cols = [c for c in df_tr.columns if c not in ("record_id", "label")]
    print(
        f"Beats -> Train: {len(df_tr)} (V={int(df_tr['label'].sum())}), "
        f"Val: {len(df_va)} (V={int(df_va['label'].sum())}), "
        f"Test: {len(df_te)} (V={int(df_te['label'].sum())})"
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(df_tr[feat_cols].values)
    y_tr = df_tr["label"].values
    X_va = scaler.transform(df_va[feat_cols].values)
    y_va = df_va["label"].values
    X_te = scaler.transform(df_te[feat_cols].values)
    y_te = df_te["label"].values

    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_tr, y_tr)

    p_va = clf.predict_proba(X_va)[:, 1]
    # Sweep threshold on Validation for high precision (spec >= 0.985, maximizing F1)
    best_thr, best_f1 = 0.50, -1.0
    for thr in np.linspace(0.50, 0.95, 19):
        m = eval_metrics(y_va, p_va, float(thr))
        print(f"  Val thr={m['threshold']:.2f} | sens={m['sensitivity']:.3f} spec={m['specificity']:.3f} prec={m['precision']:.3f} f1={m['f1']:.3f}")
        if m["specificity"] >= 0.985 and m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = float(m["threshold"])

    val_best = eval_metrics(y_va, p_va, best_thr)
    p_te = clf.predict_proba(X_te)[:, 1]
    test_res = eval_metrics(y_te, p_te, best_thr)
    test_05 = eval_metrics(y_te, p_te, 0.50)

    print(f"\nChosen Validation Threshold: {best_thr:.2f}")
    print("Frozen Test @ chosen thr:", test_res)
    print("Frozen Test @ 0.50      :", test_05)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_NPZ,
        scaler_mean=scaler.mean_.astype(np.float64),
        scaler_scale=scaler.scale_.astype(np.float64),
        model_coef=clf.coef_.astype(np.float64),
        model_intercept=clf.intercept_.astype(np.float64),
        feature_cols=np.array(feat_cols),
        threshold=np.array([best_thr], dtype=np.float64),
    )

    # Verify exact NPZ equivalence
    d = np.load(OUT_NPZ, allow_pickle=False)
    z = np.dot((df_te[feat_cols].values - d["scaler_mean"]) / d["scaler_scale"], d["model_coef"].T) + d["model_intercept"]
    p_npz = 1.0 / (1.0 + np.exp(-z[:, 0]))
    max_diff = float(np.max(np.abs(p_te - p_npz)))
    print(f"Saved {OUT_NPZ} | NPZ max_diff vs sklearn: {max_diff:.2e}")

    summary = {
        "train_records": train_recs,
        "val_records": val_recs,
        "test_records": test_recs,
        "features": feat_cols,
        "chosen_threshold": best_thr,
        "validation_metrics": val_best,
        "test_metrics_chosen_threshold": test_res,
        "test_metrics_050": test_05,
        "npz_max_diff": max_diff,
    }
    OUT_REPORT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
