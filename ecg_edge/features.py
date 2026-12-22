"""Feature extraction ported 1:1 from the training code.

Sources (verified against these files by tests/test_feature_parity.py):
  M1 + M2 features : training/final_models/artifacts/build_multisource_datasets.py
                     -> extract_features_single_window()
  M3 features      : training/model3_phase5/extract_physiological_features.py
                     -> compute_autocorrelation_features(), compute_complexity_features_strategy_b()

NOTE the two training code paths use DIFFERENT Lempel-Ziv implementations
(LZ78-style word parsing for M1/M2, LZ76 for M3). Each model gets the
variant it was trained with.
"""
from __future__ import annotations

import math

from typing import Dict, List, Optional

import numpy as np
from scipy import signal
from scipy.signal import welch

from .screeners import (
    INITIAL_RR_SEC,
    POST_BEAT_SAMPLES,
    PRE_BEAT_SAMPLES,
    RECENT_RR_LIMIT,
    detect_qrs_peaks,
    extract_afib_5s_features,
    extract_causal_beat_features,
)

FS = 360

M1_FEATURES = ["vf_band_power_ratio", "dominant_freq", "spectral_entropy", "spectral_peak_purity",
               "zero_crossings", "hjorth_mobility", "hjorth_complexity", "lz_complexity",
               "calibrated_ptp", "calibrated_std"]
M2_FEATURES = ["mean_rr", "rr_cv", "qrs_width", "peak_count", "dominant_freq",
               "vf_band_power_ratio", "spectral_entropy", "zero_crossings", "hjorth_mobility",
               "hjorth_complexity", "calibrated_ptp", "calibrated_std"]
M3_FEATURES = ["lz_complexity", "ac_decay_time", "ac_zero_crossing_lag",
               "ac_max_peak_ratio", "sample_entropy", "hjorth_mobility"]

XGB6_FEATURES = [
    # 12 non-redundant M1/M2 global spectral, complexity, and rate descriptors
    # (dead constant `qrs_width` and |r|=0.9996 duplicate `vf_band_power_ratio` excluded)
    "calibrated_ptp", "calibrated_std", "zero_crossings",
    "dominant_freq", "spectral_entropy", "spectral_peak_purity",
    "hjorth_mobility", "hjorth_complexity", "lz_complexity",
    "peak_count", "mean_rr", "rr_cv",
    # 15 AFib-specialist short-window RR-dispersion & f-band descriptors
    "n_beats", "hr_mean_bpm", "hr_std_bpm", "afib_rr_cv",
    "rr_rmssd", "rr_mad", "rr_pnn50", "rr_sample_dispersion",
    "rr_turning_point_ratio", "alternating_sign_index",
    "f_band_power_ratio", "f_band_flatness", "f_band_peak_purity",
    "p_band_power_ratio", "qrs_power_ratio",
    # 12 causal beat-level ectopic & morphological dispersion descriptors
    "beat_eval_count", "beat_qrs_width_max_ms", "beat_qrs_width_mean_ms", "beat_qrs_width_std_ms",
    "beat_prematurity_min", "beat_comp_pause_max", "beat_ptp_ratio_max_min",
    "beat_morph_dist_max", "beat_morph_dist_std", "beat_neg_peak_frac",
    "beat_skew_abs_max", "beat_kurt_min",
    # 30 polarity-invariant rate-normalized RR, Poincare, lag-1 autocorr, P-wave,
    # template-correlation, and normalized spectral/waveform shape descriptors
    "abs_n_beats", "abs_hr_median_bpm", "abs_hr_mean_bpm", "abs_hr_iqr_bpm",
    "abs_rr_cv", "abs_rr_iqr_rel", "abs_nrmssd", "abs_pnn50",
    "abs_diff_med_rel", "abs_sd1_norm", "abs_sd2_norm", "abs_sd_ratio",
    "abs_tpr", "abs_rr_lag1_autocorr", "abs_rr_sign_alt_frac",
    "abs_rr_max_min_ratio", "abs_min_rr_ms", "abs_max_rr_ms",
    "abs_p_wave_ratio_med", "abs_p_wave_ratio_std",
    "beat_template_corr_min", "beat_template_corr_med", "beat_template_corr_std",
    "beat_corr_gap", "beat_corr_below_075_frac", "abs_qrs_width_med_ms",
    "lf_1_4_power_ratio", "qrs_5_20_power_ratio", "crest_factor", "win_kurtosis",
]


def features_m1_m2(sig: np.ndarray, fs: int = FS) -> dict:
    sig = np.asarray(sig, dtype=np.float64)
    ptp_val = float(np.ptp(sig))
    std_val = float(np.std(sig))
    zero_cross = int(np.sum(np.diff(sig > 0) != 0))

    nperseg = min(len(sig), int(fs * 2))
    freqs, psd = welch(sig, fs=fs, nperseg=nperseg)
    valid = (freqs >= 0.5) & (freqs <= 30.0)
    fb, pb = freqs[valid], psd[valid]
    total = np.sum(pb) + 1e-12
    vf_ratio = float(np.sum(pb[(fb >= 3.0) & (fb <= 9.0)]) / total)
    dom_idx = np.argmax(pb)
    dom_freq = float(fb[dom_idx])
    pn = pb / total
    pn = pn[pn > 0]
    spec_entropy = float(-np.sum(pn * np.log2(pn)) / np.log2(len(pn) + 1e-12))
    spec_purity = float(pb[dom_idx] / (np.median(pb) + 1e-12))

    diff1 = np.diff(sig)
    diff2 = np.diff(diff1)
    var_zero = std_val ** 2 + 1e-12
    var_d1 = float(np.var(diff1)) + 1e-12
    var_d2 = float(np.var(diff2)) + 1e-12
    mobility = float(np.sqrt(var_d1 / var_zero))
    complexity = float(np.sqrt(var_d2 / var_d1) / mobility)

    # Lempel-Ziv (word-parsing variant used for M1/M2), 90 Hz binary sequence
    step = max(1, int(round(fs / 90.0)))
    sd = sig[::step]
    binary = (sd > np.median(sd)).astype(np.int8)
    words, w, lz_count = set(), "", 0
    for b in binary:
        w += str(b)
        if w not in words:
            words.add(w)
            lz_count += 1
            w = ""
    if w:
        lz_count += 1
    n_seq = len(binary)
    lz_norm = float(lz_count * np.log2(n_seq) / n_seq) if n_seq > 0 else 0.0

    # Training peak detector (runs on the already band-passed window)
    diff_sq = diff1 ** 2
    int_len = int(fs * 0.150)
    integrated = np.convolve(diff_sq, np.ones(int_len) / int_len, mode="same")
    threshold = 0.3 * np.max(integrated) if np.max(integrated) > 0 else 1.0
    refractory = int(fs * 0.300)
    peaks, last_p = [], -refractory
    for p in range(1, len(integrated) - 1):
        if integrated[p] > integrated[p - 1] and integrated[p] > integrated[p + 1] and integrated[p] > threshold:
            if p - last_p >= refractory:
                peaks.append(p)
                last_p = p
    peak_count = len(peaks)
    if peak_count >= 2:
        rr = np.diff(peaks) / fs
        mean_rr = float(np.mean(rr))
        rr_cv = float(np.std(rr) / (mean_rr + 1e-12))
        qrs_width = 0.080
    else:
        mean_rr, rr_cv, qrs_width = 5.0, 0.0, 0.0

    return {"calibrated_ptp": ptp_val, "calibrated_std": std_val, "zero_crossings": zero_cross,
            "vf_band_power_ratio": vf_ratio, "dominant_freq": dom_freq,
            "spectral_entropy": spec_entropy, "spectral_peak_purity": spec_purity,
            "hjorth_mobility": mobility, "hjorth_complexity": complexity, "lz_complexity": lz_norm,
            "peak_count": peak_count, "mean_rr": mean_rr, "rr_cv": rr_cv, "qrs_width": qrs_width}


def _lz76(binary: bytes) -> float:
    n = len(binary)
    i, k, l, c = 0, 1, 1, 1
    while l + k <= n:
        if binary[i + k - 1] == binary[l + k - 1]:
            k += 1
        else:
            if k > 1:
                i += 1
                if i == l:
                    c += 1
                    l += k
                    i = 0
                    k = 1
                else:
                    k = 1
            else:
                c += 1
                l += 1
                i = 0
                k = 1
    b = n / (math.log2(n) if n > 1 else 1)
    return float(c / b)


def features_m3(x: np.ndarray, fs: int = FS) -> dict:
    x = np.asarray(x, dtype=np.float64)
    # --- autocorrelation (training: compute_autocorrelation_features)
    xc = x - np.mean(x)
    if float(np.var(xc)) < 1e-12:
        ac_max, decay_time, zero_lag = 0.0, 0.0, 0.0
    else:
        n = len(xc)
        r = signal.fftconvolve(xc, xc[::-1], mode="full")[n - 1:]
        rn = r / r[0]
        min_lag = int(0.2 * fs)
        max_lag = min(int(1.0 * fs), len(rn) - 1)
        cardiac = rn[min_lag:max_lag]
        ac_max = float(np.max(cardiac)) if len(cardiac) > 0 else 0.0
        di = np.where(rn < (1.0 / np.e))[0]
        decay_time = float(di[0] / fs) if len(di) > 0 else float(max_lag / fs)
        zi = np.where(rn < 0.0)[0]
        zero_lag = float(zi[0] / fs) if len(zi) > 0 else float(max_lag / fs)

    # --- complexity (training: compute_complexity_features_strategy_b)
    var_0 = float(np.var(xc))
    var_1 = float(np.var(np.diff(xc)))
    mobility = float(np.sqrt(var_1 / (var_0 + 1e-12)))
    lz = _lz76((x[::4] > np.median(x[::4])).tobytes())
    xd = x[::8].astype(np.float32)
    sd = float(np.std(xd))
    if sd > 1e-8:
        r_th = 0.2 * sd
        X2 = np.lib.stride_tricks.sliding_window_view(xd, 2)
        X3 = np.lib.stride_tricks.sliding_window_view(xd, 3)
        d2 = np.max(np.abs(X2[:, None, :] - X2[None, :, :]), axis=2)
        d3 = np.max(np.abs(X3[:, None, :] - X3[None, :, :]), axis=2)
        np.fill_diagonal(d2, np.inf)
        np.fill_diagonal(d3, np.inf)
        B, A = np.sum(d2 < r_th), np.sum(d3 < r_th)
        samp_en = float(-np.log(A / B)) if A > 0 and B > 0 else 0.0
    else:
        samp_en = 0.0
    return {"lz_complexity": lz, "ac_decay_time": decay_time, "ac_zero_crossing_lag": zero_lag,
            "ac_max_peak_ratio": ac_max, "sample_entropy": samp_en, "hjorth_mobility": mobility}


def detect_r_peaks_abs(sig_filt: np.ndarray, fs: int = FS) -> List[int]:
    """Polarity-invariant R-peak detector with 200 ms refractory period (supports up to ~300 bpm)."""
    sig = np.asarray(sig_filt, dtype=np.float64)
    if len(sig) < 16 or not np.all(np.isfinite(sig)) or float(np.ptp(sig)) < 0.05:
        return []
    nyq = 0.5 * fs
    b_qrs, a_qrs = signal.butter(2, [5.0 / nyq, 20.0 / nyq], btype="band")
    sig_qrs = signal.filtfilt(b_qrs, a_qrs, sig)
    squared = np.diff(sig_qrs) ** 2
    int_win = max(1, int(0.120 * fs))
    integrated = np.convolve(squared, np.ones(int_win) / int_win, mode="same")

    thresh = max(
        float(np.percentile(integrated, 82) * 0.35),
        0.015 * float(np.percentile(integrated, 98)),
        1e-6,
    )
    min_dist = int(0.200 * fs)
    peaks, _ = signal.find_peaks(integrated, height=thresh, distance=min_dist)

    refined: List[int] = []
    rad = int(0.055 * fs)
    for p in peaks:
        s0 = max(0, int(p) - rad)
        s1 = min(len(sig), int(p) + rad)
        if s1 > s0:
            loc = s0 + int(np.argmax(np.abs(sig[s0:s1])))
            if not refined or (loc - refined[-1]) >= min_dist:
                refined.append(loc)
    return refined


def extract_xgb6_features(
    sig: np.ndarray,
    fs: int = FS,
    m12_feats: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Extract the 69-feature unified vector for the upgraded 6-class XGBoost model."""
    x = np.asarray(sig, dtype=np.float64)
    base_feats = dict(m12_feats) if m12_feats is not None else features_m1_m2(x, fs=fs)
    afib_feats = extract_afib_5s_features(x, fs=fs)

    # Beat-level morphological dispersion & ectopic timing summary
    pvc_peaks = detect_qrs_peaks(x, fs=fs)
    recent_rrs: List[float] = []
    beat_feats: List[Dict[str, float]] = []
    aligned_waves: List[np.ndarray] = []

    for i, pk in enumerate(pvc_peaks):
        if pk < PRE_BEAT_SAMPLES or pk + POST_BEAT_SAMPLES > len(x):
            continue
        if i > 0:
            pre_rr = (pk - pvc_peaks[i - 1]) / fs
            recent_rrs.append(pre_rr)
            if len(recent_rrs) > RECENT_RR_LIMIT:
                recent_rrs.pop(0)
        else:
            pre_rr = INITIAL_RR_SEC
        med_causal = float(np.median(recent_rrs)) if recent_rrs else INITIAL_RR_SEC
        win = x[pk - PRE_BEAT_SAMPLES : pk + POST_BEAT_SAMPLES]
        bf = extract_causal_beat_features(win, pre_rr, med_causal, fs=fs)
        beat_feats.append(bf)
        w_ac = win - float(np.mean(win[:15]))
        w_std = float(np.std(w_ac))
        aligned_waves.append(w_ac / w_std if w_std > 1e-8 else np.zeros_like(w_ac))

    if beat_feats:
        widths = [b["qrs_width_ms"] for b in beat_feats]
        prems = [b["prematurity_ratio"] for b in beat_feats]
        ptps = [b["ptp_mv"] for b in beat_feats]
        skews = [abs(b["skew"]) for b in beat_feats]
        kurts = [b["kurtosis"] for b in beat_feats]
        neg_frac = float(np.mean([1.0 if abs(b["min_mv"]) > abs(b["max_mv"]) else 0.0 for b in beat_feats]))

        if len(aligned_waves) >= 2:
            mat = np.vstack(aligned_waves)
            template = np.median(mat, axis=0)
            dists = np.sqrt(np.mean((mat - template) ** 2, axis=1))
            morph_max = float(np.max(dists))
            morph_std = float(np.std(dists))
        else:
            morph_max, morph_std = 0.0, 0.0

        beat_summary = {
            "beat_eval_count": float(len(beat_feats)),
            "beat_qrs_width_max_ms": float(np.max(widths)),
            "beat_qrs_width_mean_ms": float(np.mean(widths)),
            "beat_qrs_width_std_ms": float(np.std(widths)),
            "beat_prematurity_min": float(np.min(prems)),
            "beat_comp_pause_max": float(np.max(prems)),
            "beat_ptp_ratio_max_min": float(np.max(ptps) / (np.min(ptps) + 1e-6)),
            "beat_morph_dist_max": morph_max,
            "beat_morph_dist_std": morph_std,
            "beat_neg_peak_frac": neg_frac,
            "beat_skew_abs_max": float(np.max(skews)),
            "beat_kurt_min": float(np.min(kurts)),
        }
    else:
        beat_summary = {
            "beat_eval_count": 0.0,
            "beat_qrs_width_max_ms": 0.0,
            "beat_qrs_width_mean_ms": 0.0,
            "beat_qrs_width_std_ms": 0.0,
            "beat_prematurity_min": 1.0,
            "beat_comp_pause_max": 1.0,
            "beat_ptp_ratio_max_min": 1.0,
            "beat_morph_dist_max": 0.0,
            "beat_morph_dist_std": 0.0,
            "beat_neg_peak_frac": 0.0,
            "beat_skew_abs_max": 0.0,
            "beat_kurt_min": 0.0,
        }

    # Polarity-invariant rate-normalized RR, Poincare, lag-1 autocorr & P-wave/template descriptors
    abs_pks = detect_r_peaks_abs(x, fs=fs)
    if len(abs_pks) >= 2:
        rr = np.diff(abs_pks) / float(fs)
        med_rr = float(np.median(rr))
        mean_rr = float(np.mean(rr))
        std_rr = float(np.std(rr))
        q75, q25 = float(np.percentile(rr, 75)), float(np.percentile(rr, 25))
        iqr_rr = q75 - q25
        abs_hr_med = float(60.0 / max(med_rr, 1e-4))
        abs_hr_mean = float(60.0 / max(mean_rr, 1e-4))
        abs_hr_iqr = float(60.0 / max(q25, 1e-4) - 60.0 / max(q75, 1e-4)) if q25 > 0.1 else 0.0
        abs_rr_cv = float(std_rr / max(mean_rr, 1e-4))
        abs_rr_iqr_rel = float(iqr_rr / max(med_rr, 1e-4))
        abs_rr_max_min_ratio = float(np.max(rr) / max(np.min(rr), 1e-4))
        abs_min_rr_ms = float(np.min(rr) * 1000.0)
        abs_max_rr_ms = float(np.max(rr) * 1000.0)
        if len(rr) >= 2:
            drr = np.diff(rr)
            rmssd = float(np.sqrt(np.mean(drr ** 2)))
            abs_nrmssd = float(rmssd / max(med_rr, 1e-4))
            abs_pnn50 = float(np.mean(np.abs(drr) > 0.050))
            abs_diff_med_rel = float(np.median(np.abs(drr)) / max(med_rr, 1e-4))
            sd1 = float(np.sqrt(0.5 * np.var(drr)))
            sd2_sq = 2.0 * float(np.var(rr)) - 0.5 * float(np.var(drr))
            sd2 = float(np.sqrt(max(sd2_sq, 1e-12)))
            abs_sd1_norm = float(sd1 / max(med_rr, 1e-4))
            abs_sd2_norm = float(sd2 / max(med_rr, 1e-4))
            abs_sd_ratio = float(sd1 / max(sd2, 1e-6))
            if len(rr) >= 3:
                tps = sum(
                    1
                    for k in range(1, len(rr) - 1)
                    if (rr[k] > rr[k - 1] and rr[k] > rr[k + 1])
                    or (rr[k] < rr[k - 1] and rr[k] < rr[k + 1])
                )
                abs_tpr = float(tps / max(len(rr) - 2, 1))
                rr_c = rr - mean_rr
                num = float(np.sum(rr_c[:-1] * rr_c[1:]))
                den = float(np.sqrt(np.sum(rr_c[:-1] ** 2) * np.sum(rr_c[1:] ** 2))) + 1e-9
                abs_lag1 = float(num / den) if den > 1e-8 else 0.0
                abs_alt = float(np.mean((drr[:-1] * drr[1:]) < 0.0)) if len(drr) >= 2 else 0.0
            else:
                abs_tpr = 0.0
                abs_lag1 = 0.0
                abs_alt = 0.0
        else:
            abs_nrmssd = abs_pnn50 = abs_diff_med_rel = 0.0
            abs_sd1_norm = abs_sd2_norm = abs_sd_ratio = 0.0
            abs_tpr = abs_lag1 = abs_alt = 0.0
    else:
        abs_hr_med = abs_hr_mean = abs_hr_iqr = 0.0
        abs_rr_cv = abs_rr_iqr_rel = abs_nrmssd = abs_pnn50 = abs_diff_med_rel = 0.0
        abs_sd1_norm = abs_sd2_norm = abs_sd_ratio = 0.0
        abs_tpr = abs_lag1 = abs_alt = 0.0
        abs_rr_max_min_ratio = 1.0
        abs_min_rr_ms = abs_max_rr_ms = 5000.0

    corrs, p_ratios, qrs_widths, aligned_abs = [], [], [], []
    p_pre0, p_pre1, q_rad = int(0.200 * fs), int(0.060 * fs), int(0.045 * fs)
    for pk in abs_pks:
        if pk >= PRE_BEAT_SAMPLES and pk + POST_BEAT_SAMPLES <= len(x):
            seg = x[pk - PRE_BEAT_SAMPLES : pk + POST_BEAT_SAMPLES]
            seg_c = seg - float(np.median(seg))
            sd = float(np.std(seg_c))
            if sd > 1e-8:
                aligned_abs.append(seg_c / sd)
            p_seg = x[pk - p_pre0 : pk - p_pre1]
            q_seg = x[pk - q_rad : pk + q_rad]
            p_rms = float(np.sqrt(np.mean((p_seg - float(np.median(p_seg))) ** 2)))
            q_rms = float(np.sqrt(np.mean((q_seg - float(np.median(q_seg))) ** 2))) + 1e-8
            p_ratios.append(p_rms / q_rms)
            qa = np.abs(q_seg - float(np.median(seg[:15])))
            qh = 0.25 * float(np.max(qa))
            qrs_widths.append(float(np.sum(qa >= qh) / fs * 1000.0) if qh > 0 else 0.0)

    if len(aligned_abs) >= 2:
        mat = np.vstack(aligned_abs)
        tmpl = np.median(mat, axis=0)
        tmpl_n = tmpl / (float(np.linalg.norm(tmpl)) + 1e-9)
        for row in mat:
            rn = float(np.linalg.norm(row)) + 1e-9
            corrs.append(float(np.dot(row / rn, tmpl_n)))
        corr_min = float(np.min(corrs))
        corr_med = float(np.median(corrs))
        corr_std = float(np.std(corrs))
        corr_gap = float(corr_med - corr_min)
        corr_low_frac = float(np.mean(np.asarray(corrs) < 0.75))
    else:
        corr_min, corr_med, corr_std, corr_gap, corr_low_frac = 1.0, 1.0, 0.0, 0.0, 0.0

    nperseg = min(len(x), int(fs * 2))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg)
    valid = (freqs >= 0.5) & (freqs <= 30.0)
    fb, pb = freqs[valid], psd[valid]
    tot = float(np.sum(pb)) + 1e-12
    lf_1_4 = float(np.sum(pb[(fb >= 1.0) & (fb <= 4.0)]) / tot)
    qrs_5_20 = float(np.sum(pb[(fb >= 5.0) & (fb <= 20.0)]) / tot)

    x_c = x - float(np.median(x))
    x_std = float(np.std(x_c)) + 1e-9
    crest_factor = float(np.max(np.abs(x_c)) / x_std)
    win_kurt = float(np.mean((x_c / x_std) ** 4) - 3.0)

    out = {k: float(base_feats[k]) for k in XGB6_FEATURES[:12]}
    out.update({
        "n_beats": float(afib_feats["n_beats"]),
        "hr_mean_bpm": float(afib_feats["hr_mean_bpm"]),
        "hr_std_bpm": float(afib_feats["hr_std_bpm"]),
        "afib_rr_cv": float(afib_feats["rr_cv"]),
        "rr_rmssd": float(afib_feats["rr_rmssd"]),
        "rr_mad": float(afib_feats["rr_mad"]),
        "rr_pnn50": float(afib_feats["rr_pnn50"]),
        "rr_sample_dispersion": float(afib_feats["rr_sample_dispersion"]),
        "rr_turning_point_ratio": float(afib_feats["rr_turning_point_ratio"]),
        "alternating_sign_index": float(afib_feats["alternating_sign_index"]),
        "f_band_power_ratio": float(afib_feats["f_band_power_ratio"]),
        "f_band_flatness": float(afib_feats["f_band_flatness"]),
        "f_band_peak_purity": float(afib_feats["f_band_peak_purity"]),
        "p_band_power_ratio": float(afib_feats["p_band_power_ratio"]),
        "qrs_power_ratio": float(afib_feats["qrs_power_ratio"]),
    })
    out.update(beat_summary)
    out.update({
        "abs_n_beats": float(len(abs_pks)),
        "abs_hr_median_bpm": abs_hr_med,
        "abs_hr_mean_bpm": abs_hr_mean,
        "abs_hr_iqr_bpm": abs_hr_iqr,
        "abs_rr_cv": abs_rr_cv,
        "abs_rr_iqr_rel": abs_rr_iqr_rel,
        "abs_nrmssd": abs_nrmssd,
        "abs_pnn50": abs_pnn50,
        "abs_diff_med_rel": abs_diff_med_rel,
        "abs_sd1_norm": abs_sd1_norm,
        "abs_sd2_norm": abs_sd2_norm,
        "abs_sd_ratio": abs_sd_ratio,
        "abs_tpr": abs_tpr,
        "abs_rr_lag1_autocorr": abs_lag1,
        "abs_rr_sign_alt_frac": abs_alt,
        "abs_rr_max_min_ratio": abs_rr_max_min_ratio,
        "abs_min_rr_ms": abs_min_rr_ms,
        "abs_max_rr_ms": abs_max_rr_ms,
        "abs_p_wave_ratio_med": float(np.median(p_ratios)) if p_ratios else 0.0,
        "abs_p_wave_ratio_std": float(np.std(p_ratios)) if p_ratios else 0.0,
        "beat_template_corr_min": corr_min,
        "beat_template_corr_med": corr_med,
        "beat_template_corr_std": corr_std,
        "beat_corr_gap": corr_gap,
        "beat_corr_below_075_frac": corr_low_frac,
        "abs_qrs_width_med_ms": float(np.median(qrs_widths)) if qrs_widths else 0.0,
        "lf_1_4_power_ratio": lf_1_4,
        "qrs_5_20_power_ratio": qrs_5_20,
        "crest_factor": crest_factor,
        "win_kurtosis": win_kurt,
    })
    return out
