"""Tier 3 beat-level PVC and 5 s AFib screeners (pure NumPy + SciPy, zero sklearn on Pi).

Both screeners run downstream of Policy B (M1 shockable screening and M2
4-class rhythm classification) and never execute when M1 is SHOCKABLE or
when M2 detects VENTRICULAR / BRADY_ASY.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from . import config as C

PRE_BEAT_SAMPLES = 72     # 200 ms @ 360 Hz
POST_BEAT_SAMPLES = 108   # 300 ms @ 360 Hz
EXPECTED_PVC_FEATURES = 30
EXPECTED_AFIB_FEATURES = 21
MIN_AFIB_BEATS = 3
INITIAL_RR_SEC = 0.833
RECENT_RR_LIMIT = 8


@dataclass
class PVCResult:
    evaluated_beats: int
    pvc_count: int
    max_prob: float
    probs: List[float] = field(default_factory=list)
    detected: bool = False
    frequent: bool = False  # >= 2 PVCs or >= 30% of beats (e.g., bigeminy)


@dataclass
class AFibResult:
    probability: float
    threshold: float
    detected: bool
    n_beats: int
    hr_bpm: float
    rr_cv: float
    suppressed_by: Optional[str] = None


def detect_qrs_peaks(sig_filt: np.ndarray, fs: int = C.MODEL_FS) -> List[int]:
    """PVC QRS detector centered on peak |amplitude| deflection (matches train_pvc_edge_model.py)."""
    sig = np.asarray(sig_filt, dtype=np.float64)
    if len(sig) < 16 or not np.all(np.isfinite(sig)) or float(np.ptp(sig)) < C.FLAT_PTP_MV:
        return []
    nyq = 0.5 * fs
    b_qrs, a_qrs = signal.butter(2, [5.0 / nyq, 18.0 / nyq], btype="band")
    sig_qrs = signal.filtfilt(b_qrs, a_qrs, sig)
    squared = np.diff(sig_qrs) ** 2
    int_win = max(1, int(0.150 * fs))
    integrated = np.convolve(squared, np.ones(int_win) / int_win, mode="same")

    thresh = max(float(np.percentile(integrated, 85) * 0.45), 1e-6)
    min_dist = int(0.240 * fs)
    peaks, _ = signal.find_peaks(integrated, height=thresh, distance=min_dist)

    refined: List[int] = []
    rad = int(0.060 * fs)
    for p in peaks:
        s0 = max(0, int(p) - rad)
        s1 = min(len(sig), int(p) + rad)
        if s1 > s0:
            loc = s0 + int(np.argmax(np.abs(sig[s0:s1])))
            if not refined or (loc - refined[-1]) >= min_dist:
                refined.append(loc)
    return refined


def detect_afib_r_peaks(sig_filt: np.ndarray, fs: int = C.MODEL_FS) -> List[int]:
    """AFib R-peak detector matching extract_afdb_5s_features.py (200 ms, 50 ms radius, +peak)."""
    sig = np.asarray(sig_filt, dtype=np.float64)
    if len(sig) < 16 or not np.all(np.isfinite(sig)) or float(np.ptp(sig)) < C.FLAT_PTP_MV:
        return []
    nyq = 0.5 * fs
    b_qrs, a_qrs = signal.butter(2, [5.0 / nyq, 18.0 / nyq], btype="band")
    sig_qrs = signal.filtfilt(b_qrs, a_qrs, sig)
    squared = np.diff(sig_qrs) ** 2
    int_win = int(0.150 * fs)
    integrated = np.convolve(squared, np.ones(int_win) / int_win, mode="same")

    thresh = max(float(np.percentile(integrated, 85) * 0.45), 0.02 * float(np.max(integrated)))
    if thresh <= 0.0:
        return []
    min_dist = int(0.200 * fs)
    peaks, _ = signal.find_peaks(integrated, height=thresh, distance=min_dist)

    refined_peaks: List[int] = []
    search_rad = int(0.050 * fs)
    for p in peaks:
        start_idx = max(0, int(p) - search_rad)
        end_idx = min(len(sig), int(p) + search_rad)
        if end_idx > start_idx:
            local_max = start_idx + int(np.argmax(sig[start_idx:end_idx]))
            refined_peaks.append(local_max)
    return sorted(list(set(refined_peaks)))


def extract_causal_beat_features(
    win_mv: np.ndarray,
    pre_rr_sec: float,
    median_rr_sec: float,
    fs: int = C.MODEL_FS,
) -> Dict[str, float]:
    """Extract strictly causal morphological and pre-RR features from 180-sample beat."""
    base = float(np.mean(win_mv[:15]))
    sig = win_mv - base

    ptp_val = float(np.ptp(sig))
    std_val = float(np.std(sig))
    max_val = float(np.max(sig))
    min_val = float(np.min(sig))
    energy = float(np.sum(sig ** 2))
    zero_cross = int(np.sum(np.diff(sig > 0) != 0))

    peak_idx = int(np.argmax(sig))
    trough_idx = int(np.argmin(sig))
    if std_val > 1e-12:
        z = (sig - float(np.mean(sig))) / std_val
        skew_val = float(np.mean(z ** 3))
        kurt_val = float(np.mean(z ** 4) - 3.0)
    else:
        skew_val, kurt_val = 0.0, 0.0

    diff1 = np.diff(sig)
    max_pos_slope = float(np.max(diff1)) if len(diff1) > 0 else 0.0
    max_neg_slope = float(np.min(diff1)) if len(diff1) > 0 else 0.0

    qrs_slice = np.abs(sig[max(0, PRE_BEAT_SAMPLES - 36) : min(len(sig), PRE_BEAT_SAMPLES + 36)])
    qrs_half = 0.25 * float(np.max(qrs_slice)) if len(qrs_slice) > 0 else 0.0
    qrs_width_ms = float(np.sum(qrs_slice >= qrs_half) / fs * 1000.0) if qrs_half > 0 else 0.0

    pre_rr_clip = float(np.clip(pre_rr_sec, 0.15, 4.0))
    med_rr_clip = float(np.clip(median_rr_sec, 0.25, 2.5))
    prematurity_ratio = float(pre_rr_clip / med_rr_clip)
    local_hr = float(60.0 / pre_rr_clip)

    feats: Dict[str, float] = {
        "ptp_mv": ptp_val,
        "std_mv": std_val,
        "max_mv": max_val,
        "min_mv": min_val,
        "energy": energy,
        "zero_cross": float(zero_cross),
        "peak_idx": float(peak_idx),
        "trough_idx": float(trough_idx),
        "skew": skew_val,
        "kurtosis": kurt_val,
        "max_pos_slope": max_pos_slope,
        "max_neg_slope": max_neg_slope,
        "qrs_width_ms": qrs_width_ms,
        "pre_rr_sec": pre_rr_clip,
        "prematurity_ratio": prematurity_ratio,
        "local_hr": local_hr,
    }
    decimated = sig[::13][:14]
    for idx, val in enumerate(decimated):
        feats[f"morph_{idx}"] = float(val)
    return feats


def _compute_asi(valid_rrs: np.ndarray, deadband_ms: float = 20.0) -> float:
    if len(valid_rrs) < 3:
        return 0.0
    diff_rrs = np.diff(valid_rrs)
    signs = np.zeros(len(diff_rrs), dtype=int)
    signs[diff_rrs > deadband_ms] = 1
    signs[diff_rrs < -deadband_ms] = -1
    valid_transitions, flips = 0, 0
    for i in range(len(signs) - 1):
        prod = signs[i] * signs[i + 1]
        if prod != 0:
            valid_transitions += 1
            if prod == -1:
                flips += 1
    return float(flips / valid_transitions) if valid_transitions > 0 else 0.0


def _compute_tpr(rrs: np.ndarray) -> float:
    if len(rrs) < 3:
        return 0.0
    tps = sum(
        1
        for i in range(1, len(rrs) - 1)
        if (rrs[i] > rrs[i - 1] and rrs[i] > rrs[i + 1])
        or (rrs[i] < rrs[i - 1] and rrs[i] < rrs[i + 1])
    )
    return float(tps / (len(rrs) - 2))


def _compute_lz_afib(sig_filt: np.ndarray, fs: int = C.MODEL_FS) -> float:
    step = max(1, int(round(fs / 90.0)))
    sig_down = sig_filt[::step]
    n = len(sig_down)
    if n < 10:
        return 0.0
    binary = (sig_down > np.median(sig_down)).astype(np.int8)
    words, w, lz_count = set(), "", 0
    for b in binary:
        w += str(b)
        if w not in words:
            words.add(w)
            lz_count += 1
            w = ""
    if w:
        lz_count += 1
    b_n = n / np.log2(n)
    return float(lz_count / (b_n + 1e-12))


def extract_afib_5s_features(
    sig_filt: np.ndarray,
    peaks: Optional[List[int]] = None,
    fs: int = C.MODEL_FS,
) -> Dict[str, float]:
    """Extract 21 short-window features matching extract_afdb_5s_features.py."""
    sig = np.asarray(sig_filt, dtype=np.float64)
    ac_ptp = float(np.ptp(sig))
    ac_std = float(np.std(sig))
    zero_crossings = int(np.sum(np.diff(sig > 0) != 0))
    if peaks is None:
        peaks = detect_afib_r_peaks(sig, fs=fs)
    n_beats = len(peaks)

    if n_beats >= 3:
        raw_rrs = np.diff(peaks) / fs * 1000.0
        valid_rrs = raw_rrs[(raw_rrs >= 200.0) & (raw_rrs <= 2500.0)]
    else:
        valid_rrs = np.array([])

    if len(valid_rrs) >= 2:
        hr_mean = float(60000.0 / np.mean(valid_rrs))
        hr_std = float(np.std(60000.0 / valid_rrs))
        rr_cv = float(np.std(valid_rrs) / np.mean(valid_rrs))
        diff_rrs = np.diff(valid_rrs)
        rr_rmssd = float(np.sqrt(np.mean(diff_rrs ** 2))) if len(diff_rrs) > 0 else 0.0
        rr_mad = float(np.median(np.abs(diff_rrs - np.median(diff_rrs)))) if len(diff_rrs) > 0 else 0.0
        rr_pnn50 = float(np.sum(np.abs(diff_rrs) > 50.0) / len(diff_rrs)) if len(diff_rrs) > 0 else 0.0
        q75, q25 = np.percentile(valid_rrs, [75, 25])
        med_rr = np.median(valid_rrs)
        rr_dispersion = float((q75 - q25) / (med_rr + 1e-12))
        rr_tpr = _compute_tpr(valid_rrs)
        asi = _compute_asi(valid_rrs, deadband_ms=20.0)
    else:
        hr_mean = hr_std = rr_cv = rr_rmssd = rr_mad = 0.0
        rr_pnn50 = rr_dispersion = rr_tpr = asi = 0.0

    nperseg = min(len(sig), int(2.0 * fs))
    freqs, psd = signal.welch(sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    total_power = float(np.sum(psd)) + 1e-12

    f_psd = psd[(freqs >= 3.0) & (freqs <= 9.0)]
    f_band_power_ratio = float(np.sum(f_psd) / total_power)
    geo_mean = float(np.exp(np.mean(np.log(f_psd + 1e-12))))
    arith_mean = float(np.mean(f_psd)) + 1e-12
    f_band_flatness = float(geo_mean / arith_mean)
    f_band_peak_purity = float(np.max(f_psd) / arith_mean) if len(f_psd) > 0 else 1.0

    p_band_power_ratio = float(np.sum(psd[(freqs >= 1.0) & (freqs < 3.0)]) / total_power)
    qrs_power_ratio = float(np.sum(psd[(freqs >= 10.0) & (freqs <= 25.0)]) / total_power)

    dx = np.diff(sig)
    ddx = np.diff(dx)
    var_x = float(np.var(sig)) + 1e-12
    var_dx = float(np.var(dx)) + 1e-12
    var_ddx = float(np.var(ddx)) + 1e-12
    mobility = float(np.sqrt(var_dx / var_x))
    complexity = float(np.sqrt(var_ddx / var_dx) / mobility) if mobility > 0 else 0.0
    lz_norm = _compute_lz_afib(sig, fs=fs)

    return {
        "n_beats": int(n_beats),
        "hr_mean_bpm": round(hr_mean, 2),
        "hr_std_bpm": round(hr_std, 2),
        "rr_cv": round(rr_cv, 4),
        "rr_rmssd": round(rr_rmssd, 2),
        "rr_mad": round(rr_mad, 2),
        "rr_pnn50": round(rr_pnn50, 4),
        "rr_sample_dispersion": round(rr_dispersion, 4),
        "rr_turning_point_ratio": round(rr_tpr, 4),
        "alternating_sign_index": round(asi, 4),
        "f_band_power_ratio": round(f_band_power_ratio, 4),
        "f_band_flatness": round(f_band_flatness, 4),
        "f_band_peak_purity": round(f_band_peak_purity, 3),
        "p_band_power_ratio": round(p_band_power_ratio, 4),
        "qrs_power_ratio": round(qrs_power_ratio, 4),
        "hjorth_mobility": round(mobility, 4),
        "hjorth_complexity": round(complexity, 4),
        "ac_std_mv": round(ac_std, 4),
        "ac_ptp_mv": round(ac_ptp, 4),
        "zero_crossings": int(zero_crossings),
        "lz_complexity": round(lz_norm, 4),
    }


class _LinearNPZModel:
    """Validated StandardScaler + LogisticRegression evaluator backed by .npz weights."""

    REQUIRED_KEYS = ("scaler_mean", "scaler_scale", "model_coef", "model_intercept", "feature_cols")

    def __init__(self, path: Path, default_threshold: float, expected_features: Optional[int] = None):
        if not path.exists():
            raise FileNotFoundError(f"screener weights missing: {path}")
        try:
            with np.load(path, allow_pickle=False) as d:
                missing = [k for k in self.REQUIRED_KEYS if k not in d]
                if missing:
                    raise ValueError(f"screener model {path.name} missing required keys: {missing}")

                self.cols = [str(c) for c in d["feature_cols"].ravel()]
                if not self.cols:
                    raise ValueError(f"screener model {path.name} has empty feature_cols")
                n_feat = len(self.cols)
                if expected_features is not None and n_feat != expected_features:
                    raise ValueError(
                        f"screener model {path.name} feature count {n_feat} != expected {expected_features}"
                    )

                self.mean = np.asarray(d["scaler_mean"], dtype=np.float64).ravel()
                self.scale = np.asarray(d["scaler_scale"], dtype=np.float64).ravel()
                self.coef = np.asarray(d["model_coef"], dtype=np.float64).ravel()
                intercept_arr = np.asarray(d["model_intercept"], dtype=np.float64).ravel()

                if not (len(self.mean) == len(self.scale) == len(self.coef) == n_feat):
                    raise ValueError(
                        f"screener model {path.name} array dimension mismatch: "
                        f"mean={len(self.mean)}, scale={len(self.scale)}, coef={len(self.coef)}, cols={n_feat}"
                    )
                if len(intercept_arr) != 1:
                    raise ValueError(f"screener model {path.name} intercept must be scalar, got shape {intercept_arr.shape}")
                self.intercept = float(intercept_arr[0])

                for arr_name, arr in (
                    ("scaler_mean", self.mean),
                    ("scaler_scale", self.scale),
                    ("model_coef", self.coef),
                    ("model_intercept", intercept_arr),
                ):
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"screener model {path.name} has non-finite values in {arr_name}")

                if np.any(self.scale <= 0.0):
                    raise ValueError(f"screener model {path.name} has non-positive scaler_scale entries")

                if "threshold" in d:
                    thr_arr = np.asarray(d["threshold"], dtype=np.float64).ravel()
                    if len(thr_arr) != 1 or not np.isfinite(thr_arr[0]) or not (0.0 < float(thr_arr[0]) < 1.0):
                        raise ValueError(f"screener model {path.name} has invalid threshold: {thr_arr}")
                    self.threshold = float(thr_arr[0])
                else:
                    self.threshold = float(default_threshold)
        except (OSError, KeyError, ValueError):
            raise
        except Exception as exc:
            raise ValueError(f"failed to load screener model {path.name}: {exc}") from exc

    def predict_proba(self, feats: Dict[str, float]) -> float:
        x = np.array([feats[c] for c in self.cols], dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError("non-finite feature input to screener model")
        z = float(np.dot((x - self.mean) / self.scale, self.coef) + self.intercept)
        z = max(min(z, 60.0), -60.0)
        return float(1.0 / (1.0 + math.exp(-z)))


class Tier3Screeners:
    """Loads pure-NumPy PVC and 5 s AFib models for downstream gated screening."""

    def __init__(
        self,
        pvc_path: Path = C.PVC_PATH,
        afib_path: Path = C.AFIB_PATH,
        pvc_threshold: float = C.P_PVC_BEAT_THRESHOLD,
        afib_threshold: float = C.P_AFIB_THRESHOLD,
    ):
        self.pvc_model = _LinearNPZModel(pvc_path, pvc_threshold, expected_features=EXPECTED_PVC_FEATURES)
        self.afib_model = _LinearNPZModel(afib_path, afib_threshold, expected_features=EXPECTED_AFIB_FEATURES)
        self.pvc_threshold = float(pvc_threshold)
        self.afib_threshold = float(afib_threshold)

    def screen(self, window360: np.ndarray) -> Tuple[PVCResult, AFibResult]:
        """Run beat-level PVC screening and 5 s AFib screening on conditioned 360 Hz ECG."""
        sig = np.asarray(window360, dtype=np.float64)
        if len(sig) == 0 or not np.all(np.isfinite(sig)) or float(np.ptp(sig)) < C.FLAT_PTP_MV:
            return (
                PVCResult(evaluated_beats=0, pvc_count=0, max_prob=0.0, probs=[], detected=False, frequent=False),
                AFibResult(
                    probability=0.0,
                    threshold=self.afib_threshold,
                    detected=False,
                    n_beats=0,
                    hr_bpm=0.0,
                    rr_cv=0.0,
                    suppressed_by="INSUFFICIENT_BEATS",
                ),
            )

        # 1. Causal beat-level PVC screening (matches train_pvc_edge_model.py exactly)
        pvc_peaks = detect_qrs_peaks(sig, fs=C.MODEL_FS)
        probs: List[float] = []
        recent_rrs: List[float] = []
        for i, pk in enumerate(pvc_peaks):
            if pk < PRE_BEAT_SAMPLES or pk + POST_BEAT_SAMPLES > len(sig):
                continue
            if i > 0:
                pre_rr = (pk - pvc_peaks[i - 1]) / C.MODEL_FS
                recent_rrs.append(pre_rr)
                if len(recent_rrs) > RECENT_RR_LIMIT:
                    recent_rrs.pop(0)
            else:
                pre_rr = INITIAL_RR_SEC
            med_causal = float(np.median(recent_rrs)) if recent_rrs else INITIAL_RR_SEC
            win = sig[pk - PRE_BEAT_SAMPLES : pk + POST_BEAT_SAMPLES]
            feats = extract_causal_beat_features(win, pre_rr, med_causal, fs=C.MODEL_FS)
            probs.append(self.pvc_model.predict_proba(feats))

        pvc_count = sum(1 for p in probs if p >= self.pvc_threshold)
        eval_n = len(probs)
        frequent_pvc = pvc_count >= 2 or (eval_n > 0 and (pvc_count / eval_n) >= 0.30)
        pvc_res = PVCResult(
            evaluated_beats=eval_n,
            pvc_count=pvc_count,
            max_prob=max(probs) if probs else 0.0,
            probs=probs,
            detected=pvc_count >= 1,
            frequent=frequent_pvc,
        )

        # 2. 5-second AFib screening (using AFDB-matched R-peaks + safeguards)
        afib_peaks = detect_afib_r_peaks(sig, fs=C.MODEL_FS)
        if frequent_pvc:
            afib_feats = extract_afib_5s_features(sig, afib_peaks, fs=C.MODEL_FS)
            afib_res = AFibResult(
                probability=0.0,
                threshold=self.afib_threshold,
                detected=False,
                n_beats=int(afib_feats["n_beats"]),
                hr_bpm=float(afib_feats["hr_mean_bpm"]),
                rr_cv=float(afib_feats["rr_cv"]),
                suppressed_by="FREQUENT_PVC",
            )
        elif len(afib_peaks) < MIN_AFIB_BEATS:
            afib_res = AFibResult(
                probability=0.0,
                threshold=self.afib_threshold,
                detected=False,
                n_beats=len(afib_peaks),
                hr_bpm=0.0,
                rr_cv=0.0,
                suppressed_by="INSUFFICIENT_BEATS",
            )
        else:
            afib_feats = extract_afib_5s_features(sig, afib_peaks, fs=C.MODEL_FS)
            p_afib = self.afib_model.predict_proba(afib_feats)
            afib_res = AFibResult(
                probability=p_afib,
                threshold=self.afib_threshold,
                detected=p_afib >= self.afib_threshold,
                n_beats=int(afib_feats["n_beats"]),
                hr_bpm=float(afib_feats["hr_mean_bpm"]),
                rr_cv=float(afib_feats["rr_cv"]),
            )
        return pvc_res, afib_res
