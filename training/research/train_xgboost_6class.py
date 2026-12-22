"""
6-Class XGBoost Arrhythmia Dataset Builder, Validator & ONNX Exporter (V2)
==========================================================================
Classes (id -> label):
  0: NSR
  1: TACHY
  2: BRADYCARDIA
  3: AFIB
  4: PVC
  5: VENTRICULAR

Safety & Anti-Leakage Rules:
- Exact Train-to-Serve Conditioning Parity: each 5 s window is median-removed and
  conditioned independently (`ecg_edge.preprocessing.condition`) to match live Pi
  inference (`ecg_edge.preprocessing.preprocess`).
- Uses the exact shared `extract_xgb6_features()` (69 features) from
  `ecg_edge.features` with polarity-invariant R-peak detection, rate-normalized
  RR irregularity, Poincare, lag-1 RR autocorr, P-wave ratio, and template corr.
- Rate-verified label hygiene: filters out sub-100 bpm SVTA (`vfdb_611`), fast
  PAC bursts inside `mitdb_232` `(SBR`, and mislabeled rate outliers inside `(N`.
- Groups MIT-BIH records 201 & 202 under one shared `patient_id` and enforces
  strict `StratifiedGroupKFold(n_splits=5)` grouped by `patient_id`.
- Exports final 6-class XGBoost model to `models/arrhythmia_xgboost_6class.onnx`
  and verifies full-dataset ONNX Runtime numerical parity.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import wfdb
import xgboost as xgb
import onnxmltools
import onnxruntime as ort
from onnxmltools.convert.common.data_types import FloatTensorType
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ecg_edge.features import XGB6_FEATURES, extract_xgb6_features
from ecg_edge.preprocessing import condition
from ecg_edge.quality import evaluate as evaluate_quality
from ecg_edge.screeners import POST_BEAT_SAMPLES, PRE_BEAT_SAMPLES

TARGET_FS = 360
WIN_SEC = 5.0
WIN_SAMPLES = int(TARGET_FS * WIN_SEC)  # 1800

CLASSES_6 = ["NSR", "TACHY", "BRADYCARDIA", "AFIB", "PVC", "VENTRICULAR"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES_6)}

OUT_DIR = PROJECT_ROOT / "training" / "research" / "xgboost_6class"
OUT_CSV = OUT_DIR / "xgboost_6class_dataset.csv"
OUT_METRICS = OUT_DIR / "xgboost_6class_metrics.json"
OUT_ONNX = PROJECT_ROOT / "models" / "arrhythmia_xgboost_6class.onnx"


def _resample_only(sig: np.ndarray, fs_in: float) -> np.ndarray:
    x = np.asarray(sig, dtype=np.float64)
    x = x - np.median(x)
    if int(round(fs_in)) != TARGET_FS:
        if int(round(fs_in)) == 250:
            x = resample_poly(x, 36, 25, padtype="line")
        else:
            x = resample_poly(x, TARGET_FS, int(round(fs_in)), padtype="line")
    return x


def _condition_5s(raw_360_win: np.ndarray) -> np.ndarray:
    x = np.asarray(raw_360_win, dtype=np.float64)
    return condition(x - np.median(x))


def _process_win(raw_360_win: np.ndarray) -> Dict[str, float] | None:
    if len(raw_360_win) != WIN_SAMPLES or not np.all(np.isfinite(raw_360_win)):
        return None
    w = _condition_5s(raw_360_win)
    q = evaluate_quality(w, w)
    if not q.ok:
        return None
    return extract_xgb6_features(w, fs=TARGET_FS)


def _evenly_cap(items: List, max_n: int) -> List:
    if len(items) <= max_n:
        return items
    idx = np.linspace(0, len(items) - 1, max_n, dtype=int)
    return [items[i] for i in idx]


def _parse_header_metadata(header_text: str) -> Dict[str, Dict]:
    channels = {}
    for line in header_text.splitlines()[1:]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 9:
            ch_name = parts[8]
            gain_str = parts[2].split("/")[0]
            gain = float(gain_str) if gain_str != "0" else 200.0
            baseline = float(parts[4]) if len(parts) > 4 else 0.0
            adc_zero = float(parts[2].split("(")[1].split(")")[0]) if "(" in parts[2] else 0.0
            channels[ch_name] = {"gain": gain, "baseline": baseline, "adc_zero": adc_zero}
    return channels


def build_dataset() -> pd.DataFrame:
    t0 = time.time()
    rows: List[Dict] = []

    def add_row(feats: Dict[str, float], record_id: str, patient_id: str, source: str, win_idx: int, label: str):
        row = {k: float(feats[k]) for k in XGB6_FEATURES}
        row.update({
            "record_id": record_id,
            "patient_id": patient_id,
            "dataset_source": source,
            "window_index": int(win_idx),
            "label_name": label,
            "label_id": CLASS_TO_ID[label],
        })
        rows.append(row)

    # ------------------------------------------------------------------
    # 1. Challenge 2015 (True Alarms: VT, VF, Tachycardia, Bradycardia)
    # ------------------------------------------------------------------
    c2015_path = PROJECT_ROOT / "mitbih-vtvtf.zip"
    if c2015_path.exists():
        with zipfile.ZipFile(c2015_path) as outer:
            inner_info = next(i for i in outer.infolist() if i.filename.endswith("training.zip"))
            with zipfile.ZipFile(io.BytesIO(outer.read(inner_info))) as inner:
                true_alarms = {}
                for line in inner.read("training/ALARMS").decode("utf-8").splitlines():
                    p = line.strip().split(",")
                    if len(p) == 3 and p[2] == "1":
                        true_alarms[p[0]] = p[1]

                print(f"[1/5] Challenge 2015: {len(true_alarms)} true alarm records...", flush=True)
                for rec_id, alarm_type in sorted(true_alarms.items()):
                    if alarm_type in ("Ventricular_Tachycardia", "Ventricular_Flutter_Fib"):
                        lbl = "VENTRICULAR"
                    elif alarm_type == "Tachycardia":
                        lbl = "TACHY"
                    elif alarm_type == "Bradycardia":
                        lbl = "BRADYCARDIA"
                    else:
                        continue

                    hea_name, mat_name = f"training/{rec_id}.hea", f"training/{rec_id}.mat"
                    if hea_name not in inner.namelist() or mat_name not in inner.namelist():
                        continue
                    header_text = inner.read(hea_name).decode("utf-8")
                    ch_meta = _parse_header_metadata(header_text)
                    target_ch = "II" if "II" in ch_meta else (list(ch_meta.keys())[0] if ch_meta else None)
                    if not target_ch:
                        continue
                    mat = loadmat(io.BytesIO(inner.read(mat_name)))["val"]
                    ch_idx = 0
                    for idx, line in enumerate(header_text.splitlines()[1:]):
                        if len(line.split()) >= 9 and line.split()[8] == target_ch:
                            ch_idx = idx
                            break
                    m = ch_meta[target_ch]
                    calib = (mat[ch_idx].astype(np.float64) - m["adc_zero"]) / m["gain"] + m["baseline"]
                    sig_360 = _resample_only(calib, 250)

                    alarm_end = min(len(sig_360), int(300 * TARGET_FS))
                    alarm_start = max(0, alarm_end - 3 * WIN_SAMPLES)
                    for s0 in range(alarm_start, alarm_end - WIN_SAMPLES + 1, WIN_SAMPLES):
                        feats = _process_win(sig_360[s0 : s0 + WIN_SAMPLES])
                        if feats is None:
                            continue
                        hr = feats["abs_hr_median_bpm"]
                        if lbl == "TACHY" and (hr < 100.0 or feats["abs_n_beats"] < 8):
                            continue
                        if lbl == "BRADYCARDIA" and (hr >= 60.0 or hr <= 15.0 or feats["abs_n_beats"] > 5):
                            continue
                        add_row(feats, f"c2015_{rec_id}", f"c2015_{rec_id}", "c2015", s0 // WIN_SAMPLES, lbl)

    # ------------------------------------------------------------------
    # 2. VFDB (22 records: VF/VT, SBR, AFIB, SVTA, rate-verified NSR/TACHY/BRADY)
    # ------------------------------------------------------------------
    vfdb_path = PROJECT_ROOT / "VFDB.zip"
    if vfdb_path.exists():
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(vfdb_path) as z:
                z.extractall(tmpdir)
            records = sorted({f.split(".")[0] for f in os.listdir(tmpdir) if f.endswith(".dat")})
            print(f"[2/5] VFDB: {len(records)} records...", flush=True)
            for rec in records:
                try:
                    rec_obj = wfdb.rdrecord(os.path.join(tmpdir, rec))
                    ann = wfdb.rdann(os.path.join(tmpdir, rec), "atr")
                except Exception:
                    continue
                sig_360 = _resample_only(rec_obj.p_signal[:, 0], rec_obj.fs)
                ratio = TARGET_FS / rec_obj.fs
                boundaries = [(int(s * ratio), note.strip().rstrip("\x00")) for s, note in zip(ann.sample, ann.aux_note)]

                cands = {"VENTRICULAR": [], "BRADYCARDIA": [], "AFIB": [], "TACHY": [], "N_RAW": []}
                for start in range(0, len(sig_360) - WIN_SAMPLES + 1, WIN_SAMPLES):
                    end = start + WIN_SAMPLES
                    if any(start < bs < end for bs, _ in boundaries):
                        continue
                    active = [note for bs, note in boundaries if bs <= start]
                    curr = active[-1] if active else ""
                    if not curr or "(NOISE" in curr or "(ASYS" in curr or "(NOD" in curr:
                        continue
                    if any(x in curr for x in ("(VT", "(VF", "(VFIB", "(VFL")):
                        cands["VENTRICULAR"].append(start)
                    elif "(SBR" in curr:
                        cands["BRADYCARDIA"].append(start)
                    elif "(AFIB" in curr:
                        cands["AFIB"].append(start)
                    elif "(SVTA" in curr:
                        cands["TACHY"].append(start)
                    elif "(N" in curr or "(NSR" in curr:
                        cands["N_RAW"].append(start)

                for lbl, cap in [("VENTRICULAR", 35), ("AFIB", 40)]:
                    kept = 0
                    for start in _evenly_cap(cands[lbl], cap * 2):
                        feats = _process_win(sig_360[start : start + WIN_SAMPLES])
                        if feats:
                            add_row(feats, f"vfdb_{rec}", f"vfdb_{rec}", "vfdb", start // WIN_SAMPLES, lbl)
                            kept += 1
                            if kept >= cap:
                                break
                for start in _evenly_cap(cands["BRADYCARDIA"], 80):
                    feats = _process_win(sig_360[start : start + WIN_SAMPLES])
                    if feats and 20.0 <= feats["abs_hr_median_bpm"] < 60.0 and feats["abs_n_beats"] <= 5:
                        add_row(feats, f"vfdb_{rec}", f"vfdb_{rec}", "vfdb", start // WIN_SAMPLES, "BRADYCARDIA")
                for start in _evenly_cap(cands["TACHY"], 80):
                    feats = _process_win(sig_360[start : start + WIN_SAMPLES])
                    if feats and feats["abs_hr_median_bpm"] > 100.0 and feats["abs_n_beats"] >= 8:
                        add_row(feats, f"vfdb_{rec}", f"vfdb_{rec}", "vfdb", start // WIN_SAMPLES, "TACHY")

                nsr_n, tachy_n, brady_n = 0, 0, 0
                for start in _evenly_cap(cands["N_RAW"], 180):
                    feats = _process_win(sig_360[start : start + WIN_SAMPLES])
                    if not feats:
                        continue
                    hr, cv = feats["abs_hr_median_bpm"], feats["abs_rr_cv"]
                    if 55.0 <= hr <= 100.0 and cv < 0.15 and nsr_n < 25:
                        add_row(feats, f"vfdb_{rec}", f"vfdb_{rec}", "vfdb", start // WIN_SAMPLES, "NSR")
                        nsr_n += 1
                    elif 105.0 <= hr <= 170.0 and cv < 0.10 and feats["beat_template_corr_min"] > 0.70 and tachy_n < 25:
                        add_row(feats, f"vfdb_{rec}", f"vfdb_{rec}", "vfdb", start // WIN_SAMPLES, "TACHY")
                        tachy_n += 1
                    elif 25.0 <= hr < 55.0 and cv < 0.15 and feats["beat_template_corr_min"] > 0.70 and brady_n < 25:
                        add_row(feats, f"vfdb_{rec}", f"vfdb_{rec}", "vfdb", start // WIN_SAMPLES, "BRADYCARDIA")
                        brady_n += 1

    # ------------------------------------------------------------------
    # 3. CUDB (35 records: VT / VF / VFL / rate-verified NSR/TACHY/BRADY)
    # ------------------------------------------------------------------
    cudb_path = PROJECT_ROOT / "cu-ventricular-tachyarrhythmia-database-1.0.0.zip"
    if cudb_path.exists():
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(cudb_path) as z:
                z.extractall(tmpdir)
            base = Path(tmpdir) / "cu-ventricular-tachyarrhythmia-database-1.0.0"
            records = sorted([p.stem for p in base.glob("*.dat")])
            print(f"[3/5] CUDB: {len(records)} records...", flush=True)
            for rec in records:
                try:
                    rec_obj = wfdb.rdrecord(str(base / rec))
                    ann = wfdb.rdann(str(base / rec), "atr")
                except Exception:
                    continue
                sig_360 = _resample_only(rec_obj.p_signal[:, 0], rec_obj.fs)
                ratio = TARGET_FS / rec_obj.fs
                boundaries = []
                for s, sym, note in zip(ann.sample, ann.symbol, ann.aux_note):
                    txt = (note or "").strip().rstrip("\x00")
                    if txt:
                        boundaries.append((int(s * ratio), txt))
                    elif sym == "[":
                        boundaries.append((int(s * ratio), "(VF"))
                    elif sym == "]":
                        boundaries.append((int(s * ratio), "(N"))

                vent_cands, n_cands = [], []
                for start in range(0, len(sig_360) - WIN_SAMPLES + 1, WIN_SAMPLES):
                    end = start + WIN_SAMPLES
                    if any(start < bs < end for bs, _ in boundaries):
                        continue
                    active = [note for bs, note in boundaries if bs <= start]
                    curr = active[-1] if active else "(N"
                    if any(x in curr for x in ("(VT", "(VF", "(VFL")):
                        vent_cands.append(start)
                    elif "(N" in curr:
                        n_cands.append(start)

                kept = 0
                for start in _evenly_cap(vent_cands, 60):
                    feats = _process_win(sig_360[start : start + WIN_SAMPLES])
                    if feats:
                        add_row(feats, f"cudb_{rec}", f"cudb_{rec}", "cudb", start // WIN_SAMPLES, "VENTRICULAR")
                        kept += 1
                        if kept >= 35:
                            break
                nsr_n, tachy_n, brady_n = 0, 0, 0
                for start in _evenly_cap(n_cands, 90):
                    feats = _process_win(sig_360[start : start + WIN_SAMPLES])
                    if not feats:
                        continue
                    hr, cv = feats["abs_hr_median_bpm"], feats["abs_rr_cv"]
                    if 55.0 <= hr <= 100.0 and cv < 0.15 and nsr_n < 20:
                        add_row(feats, f"cudb_{rec}", f"cudb_{rec}", "cudb", start // WIN_SAMPLES, "NSR")
                        nsr_n += 1
                    elif 105.0 <= hr <= 170.0 and cv < 0.10 and feats["beat_template_corr_min"] > 0.70 and tachy_n < 20:
                        add_row(feats, f"cudb_{rec}", f"cudb_{rec}", "cudb", start // WIN_SAMPLES, "TACHY")
                        tachy_n += 1
                    elif 25.0 <= hr < 55.0 and cv < 0.15 and feats["beat_template_corr_min"] > 0.70 and brady_n < 20:
                        add_row(feats, f"cudb_{rec}", f"cudb_{rec}", "cudb", start // WIN_SAMPLES, "BRADYCARDIA")
                        brady_n += 1

    # ------------------------------------------------------------------
    # 4. MIT-BIH Arrhythmia Database (48 records; 201 & 202 shared patient_id)
    # ------------------------------------------------------------------
    mit_path = PROJECT_ROOT / "MITBIH.zip"
    if mit_path.exists():
        with zipfile.ZipFile(mit_path) as z:
            csv_files = sorted([f for f in z.namelist() if f.endswith(".csv") and "/" not in f])
            print(f"[4/5] MIT-BIH: {len(csv_files)} records...", flush=True)
            for fname in csv_files:
                rec_id = fname.replace(".csv", "")
                ann_name = f"{rec_id}annotations.txt"
                if ann_name not in z.namelist():
                    continue
                with z.open(fname) as f:
                    df_csv = pd.read_csv(f)
                mlii_cols = [c for c in df_csv.columns if "MLII" in c]
                if not mlii_cols:
                    continue
                sig_360 = (df_csv[mlii_cols[0]].values.astype(np.float64) - 1024.0) / 200.0
                patient_id = "mitdb_sub_201_202" if rec_id in ("201", "202") else f"mitdb_{rec_id}"

                beat_samples: List[int] = []
                beat_syms: List[str] = []
                rhythm_markers: List[tuple[int, str]] = []
                for line in z.read(ann_name).decode("utf-8", errors="replace").splitlines()[1:]:
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    try:
                        s_idx = int(parts[1])
                    except ValueError:
                        continue
                    sym = parts[2]
                    if sym in ("N", "V", "A", "L", "R", "F", "a", "J", "S", "E", "j", "e", "/"):
                        beat_samples.append(s_idx)
                        beat_syms.append(sym)
                    for tok in parts[2:]:
                        if tok.startswith("("):
                            rhythm_markers.append((s_idx, tok))

                beat_arr = np.asarray(beat_samples, dtype=np.int64)
                cands = {c: [] for c in CLASSES_6}

                for start in range(0, len(sig_360) - WIN_SAMPLES + 1, WIN_SAMPLES):
                    end = start + WIN_SAMPLES
                    if any(start < rs < end for rs, _ in rhythm_markers):
                        continue
                    active = [m for rs, m in rhythm_markers if rs <= start]
                    curr = active[-1] if active else "(N"
                    if "(NOISE" in curr or "(P" in curr:
                        continue

                    in_win = (beat_arr >= start + PRE_BEAT_SAMPLES) & (beat_arr <= end - POST_BEAT_SAMPLES)
                    win_syms = [beat_syms[k] for k in np.where(in_win)[0]]
                    v_cnt = sum(1 for s in win_syms if s == "V")
                    a_cnt = sum(1 for s in win_syms if s in ("A", "a", "J", "S"))

                    if curr in ("(VT", "(VFL"):
                        cands["VENTRICULAR"].append(start)
                    elif curr == "(AFIB":
                        if v_cnt <= 1:
                            cands["AFIB"].append(start)
                    elif curr == "(SVTA":
                        cands["TACHY"].append(start)
                    elif curr == "(SBR":
                        if len(win_syms) >= 2 and a_cnt == 0:
                            true_hr = 60.0 / float(np.mean(np.diff(beat_arr[in_win]) / TARGET_FS))
                            if true_hr < 58.0:
                                cands["BRADYCARDIA"].append(start)
                    elif curr in ("(N", "(B", "(T"):
                        if v_cnt >= 1:
                            cands["PVC"].append(start)
                        elif v_cnt == 0 and a_cnt == 0 and len(win_syms) >= 3:
                            true_hr = 60.0 / float(np.mean(np.diff(beat_arr[in_win]) / TARGET_FS))
                            if true_hr < 55.0:
                                cands["BRADYCARDIA"].append(start)
                            elif 58.0 <= true_hr <= 100.0:
                                cands["NSR"].append(start)
                            elif true_hr > 104.0:
                                cands["TACHY"].append(start)

                caps = {"PVC": 40, "AFIB": 40, "NSR": 25, "TACHY": 40, "BRADYCARDIA": 40, "VENTRICULAR": 40}
                for lbl, cap in caps.items():
                    kept = 0
                    for start in _evenly_cap(cands[lbl], cap * 2):
                        feats = _process_win(sig_360[start : start + WIN_SAMPLES])
                        if not feats:
                            continue
                        hr = feats["abs_hr_median_bpm"]
                        if lbl == "TACHY" and (hr < 100.0 or feats["abs_n_beats"] < 8):
                            continue
                        if lbl == "BRADYCARDIA" and (hr >= 60.0 or feats["abs_n_beats"] > 5):
                            continue
                        if lbl == "NSR" and not (55.0 <= hr <= 102.0):
                            continue
                        add_row(feats, f"mitdb_{rec_id}", patient_id, "mitdb", start // WIN_SAMPLES, lbl)
                        kept += 1
                        if kept >= cap:
                            break

    # ------------------------------------------------------------------
    # 5. AFDB Raw (23 records: AFIB & rate-verified NSR/TACHY/BRADY)
    # ------------------------------------------------------------------
    afdb_dir = PROJECT_ROOT / "training" / "research" / "afib_experiment" / "data" / "afdb" / "raw"
    if afdb_dir.exists():
        afdb_recs = sorted([p.stem for p in afdb_dir.glob("*.dat")])
        print(f"[5/5] AFDB: {len(afdb_recs)} records...", flush=True)
        for rec_id in afdb_recs:
            try:
                rec_obj = wfdb.rdrecord(str(afdb_dir / rec_id), physical=True)
                ann = wfdb.rdann(str(afdb_dir / rec_id), "atr")
            except Exception:
                continue
            sig_360 = _resample_only(rec_obj.p_signal[:, 1], rec_obj.fs)
            ratio = TARGET_FS / rec_obj.fs
            boundaries = [(int(s * ratio), note.strip().rstrip("\x00")) for s, note in zip(ann.sample, ann.aux_note)]
            guard = int(2.5 * TARGET_FS)

            afib_cands, n_cands = [], []
            for start in range(0, len(sig_360) - WIN_SAMPLES + 1, WIN_SAMPLES):
                end = start + WIN_SAMPLES
                if boundaries and start < boundaries[0][0]:
                    continue
                if any((start - guard) < bs < (end + guard) for bs, _ in boundaries):
                    continue
                active = [note for bs, note in boundaries if bs <= start]
                curr = active[-1] if active else ""
                if curr == "(AFIB":
                    afib_cands.append(start)
                elif curr == "(N":
                    n_cands.append(start)

            kept_afib = 0
            for start in _evenly_cap(afib_cands, 90):
                feats = _process_win(sig_360[start : start + WIN_SAMPLES])
                if feats:
                    add_row(feats, f"afdb_{rec_id}", f"afdb_{rec_id}", "afdb", start // WIN_SAMPLES, "AFIB")
                    kept_afib += 1
                    if kept_afib >= 45:
                        break
            nsr_n, tachy_n, brady_n = 0, 0, 0
            for start in _evenly_cap(n_cands, 150):
                feats = _process_win(sig_360[start : start + WIN_SAMPLES])
                if not feats:
                    continue
                hr, cv = feats["abs_hr_median_bpm"], feats["abs_rr_cv"]
                if 55.0 <= hr <= 100.0 and cv < 0.15 and nsr_n < 25:
                    add_row(feats, f"afdb_{rec_id}", f"afdb_{rec_id}", "afdb", start // WIN_SAMPLES, "NSR")
                    nsr_n += 1
                elif 105.0 <= hr <= 170.0 and cv < 0.10 and feats["beat_template_corr_min"] > 0.70 and tachy_n < 25:
                    add_row(feats, f"afdb_{rec_id}", f"afdb_{rec_id}", "afdb", start // WIN_SAMPLES, "TACHY")
                    tachy_n += 1
                elif 25.0 <= hr < 55.0 and cv < 0.15 and feats["beat_template_corr_min"] > 0.70 and brady_n < 25:
                    add_row(feats, f"afdb_{rec_id}", f"afdb_{rec_id}", "afdb", start // WIN_SAMPLES, "BRADYCARDIA")
                    brady_n += 1

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Dataset built in {time.time() - t0:.1f}s -> {len(df)} windows across {df['patient_id'].nunique()} unique patients.", flush=True)
    print(pd.crosstab(df["dataset_source"], df["label_name"], margins=True).to_string(), flush=True)
    return df


def train_and_export(df: pd.DataFrame) -> Dict:
    X = df[XGB6_FEATURES].values.astype(np.float32)
    y = df["label_id"].values.astype(np.int64)
    groups = df["patient_id"].values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(df), len(CLASSES_6)), dtype=np.float64)
    oof_pred = np.zeros(len(df), dtype=np.int64)
    fold_stats = []

    params = dict(
        n_estimators=450,
        max_depth=5,
        learning_rate=0.03,
        min_child_weight=5,
        gamma=0.1,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=4.0,
        objective="multi:softprob",
        num_class=len(CLASSES_6),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups)):
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx])), f"Patient leakage in fold {fold}!"
        sw = compute_sample_weight("balanced", y[tr_idx])
        clf = xgb.XGBClassifier(**params)
        clf.fit(X[tr_idx], y[tr_idx], sample_weight=sw)
        p = clf.predict_proba(X[va_idx])
        p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        pred = np.argmax(p, axis=1)
        oof_probs[va_idx] = p
        oof_pred[va_idx] = pred
        fold_stats.append({
            "fold": fold,
            "val_windows": int(len(va_idx)),
            "val_patients": int(len(set(groups[va_idx]))),
            "accuracy": round(float(accuracy_score(y[va_idx], pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y[va_idx], pred)), 4),
            "macro_f1": round(float(f1_score(y[va_idx], pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y[va_idx], pred, average="weighted", zero_division=0)), 4),
        })

    acc = float(accuracy_score(y, oof_pred))
    bal_acc = float(balanced_accuracy_score(y, oof_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y, oof_pred, average="macro", zero_division=0)
    w_p, w_r, weighted_f1, _ = precision_recall_fscore_support(y, oof_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y, oof_pred, labels=list(range(len(CLASSES_6))))
    prec, rec, f1_cls, sup = precision_recall_fscore_support(y, oof_pred, labels=list(range(len(CLASSES_6))), zero_division=0)
    yb = label_binarize(y, classes=list(range(len(CLASSES_6))))
    roc_cls = [float(roc_auc_score(yb[:, i], oof_probs[:, i])) for i in range(len(CLASSES_6))]
    pr_cls = [float(average_precision_score(yb[:, i], oof_probs[:, i])) for i in range(len(CLASSES_6))]
    brier = float(np.mean([brier_score_loss(yb[:, i], oof_probs[:, i]) for i in range(len(CLASSES_6))]))
    nll = float(log_loss(y, np.clip(oof_probs, 1e-7, 1.0)))

    f_acc = [f["accuracy"] for f in fold_stats]
    f_bal = [f["balanced_accuracy"] for f in fold_stats]
    f_mf1 = [f["macro_f1"] for f in fold_stats]
    f_wf1 = [f["weighted_f1"] for f in fold_stats]

    print("\n=== 5-FOLD PATIENT-DISJOINT OOF RESULTS (UPGRADED 6-CLASS XGBOOST V2) ===", flush=True)
    print(f"Accuracy={acc:.4f} ({np.mean(f_acc):.4f}+-{np.std(f_acc, ddof=1):.4f}) | "
          f"BalAcc={bal_acc:.4f} ({np.mean(f_bal):.4f}+-{np.std(f_bal, ddof=1):.4f})", flush=True)
    print(f"MacroF1={macro_f1:.4f} ({np.mean(f_mf1):.4f}+-{np.std(f_mf1, ddof=1):.4f}) | "
          f"WeightedF1={weighted_f1:.4f} ({np.mean(f_wf1):.4f}+-{np.std(f_wf1, ddof=1):.4f})", flush=True)
    print(f"Macro ROC-AUC={np.mean(roc_cls):.4f} | Macro PR-AUC={np.mean(pr_cls):.4f} | NLL={nll:.4f} | Brier={brier:.4f}", flush=True)
    print("Confusion Matrix (rows=true, cols=pred):\n", cm, flush=True)
    for i, name in enumerate(CLASSES_6):
        print(f"  {name:12s} | sup={int(sup[i]):>4} | prec={prec[i]:.4f} | rec={rec[i]:.4f} | f1={f1_cls[i]:.4f} | roc_auc={roc_cls[i]:.4f} | pr_auc={pr_cls[i]:.4f}", flush=True)

    # Train final model on full verified dataset & export to ONNX
    sw_all = compute_sample_weight("balanced", y)
    final_clf = xgb.XGBClassifier(**params)
    final_clf.fit(X, y, sample_weight=sw_all)

    onx = onnxmltools.convert_xgboost(
        final_clf,
        initial_types=[("X", FloatTensorType([None, len(XGB6_FEATURES)]))],
        target_opset=15,
    )
    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_ONNX, "wb") as f:
        f.write(onx.SerializeToString())

    # Full-dataset numerical parity check between XGBClassifier and ONNX Runtime
    sess = ort.InferenceSession(str(OUT_ONNX), providers=["CPUExecutionProvider"])
    out_lab, out_prob = sess.run(None, {"X": X})
    xgb_prob = final_clf.predict_proba(X)
    max_diff = float(np.max(np.abs(xgb_prob - out_prob)))
    label_eq = bool(np.array_equal(out_lab, np.argmax(out_prob, axis=1))) and bool(np.array_equal(out_lab, np.argmax(xgb_prob, axis=1)))
    print(f"\nExported {OUT_ONNX} ({OUT_ONNX.stat().st_size:,} bytes) | Full-dataset ORT max_diff={max_diff:.2e} | argmax_ok={label_eq}", flush=True)
    assert max_diff < 1e-4 and label_eq

    metrics = {
        "classes": CLASSES_6,
        "feature_count": len(XGB6_FEATURES),
        "features": XGB6_FEATURES,
        "total_windows": int(len(df)),
        "unique_patients": int(df["patient_id"].nunique()),
        "dataset_sources": {k: int(v) for k, v in df["dataset_source"].value_counts().items()},
        "oof_metrics": {
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_precision": round(float(w_p), 4),
            "weighted_recall": round(float(w_r), 4),
            "weighted_f1": round(weighted_f1, 4),
            "macro_roc_auc": round(float(np.mean(roc_cls)), 4),
            "macro_pr_auc": round(float(np.mean(pr_cls)), 4),
            "log_loss": round(nll, 4),
            "brier_score": round(brier, 4),
            "fold_mean_std": {
                "accuracy": [round(float(np.mean(f_acc)), 4), round(float(np.std(f_acc, ddof=1)), 4)],
                "balanced_accuracy": [round(float(np.mean(f_bal)), 4), round(float(np.std(f_bal, ddof=1)), 4)],
                "macro_f1": [round(float(np.mean(f_mf1)), 4), round(float(np.std(f_mf1, ddof=1)), 4)],
                "weighted_f1": [round(float(np.mean(f_wf1)), 4), round(float(np.std(f_wf1, ddof=1)), 4)],
            },
            "folds": fold_stats,
            "confusion_matrix": cm.tolist(),
            "per_class": {
                CLASSES_6[i]: {
                    "support": int(sup[i]),
                    "precision": round(float(prec[i]), 4),
                    "recall": round(float(rec[i]), 4),
                    "f1": round(float(f1_cls[i]), 4),
                    "roc_auc": round(roc_cls[i], 4),
                    "pr_auc": round(pr_cls[i], 4),
                }
                for i in range(len(CLASSES_6))
            },
        },
        "onnx_export": {
            "path": str(OUT_ONNX.relative_to(PROJECT_ROOT)),
            "size_bytes": int(OUT_ONNX.stat().st_size),
            "ort_max_diff_vs_xgb": max_diff,
            "argmax_match": label_eq,
        },
    }
    OUT_METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    df_all = build_dataset()
    train_and_export(df_all)
