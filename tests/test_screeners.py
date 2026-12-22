"""Regression tests for Tier 3 PVC causality, AFib safeguards, NPZ validation, and gating."""
import ast
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import scipy.signal as signal

from ecg_edge import config as C
from ecg_edge import preprocessing as P
from ecg_edge import screeners as S
from ecg_edge.acquisition import MockADS1292R
from ecg_edge.models import ModelOutput
from ecg_edge.pipeline import process_window, run_cycle
from ecg_edge.simulator import _beats, synth_ecg

TRAIN_AFIB = Path(__file__).resolve().parents[1] / "training" / "research" / "afib_5s_classifier" / "extract_afdb_5s_features.py"


def _save_valid_npz(path: Path, n_feat: int):
    np.savez(
        path,
        scaler_mean=np.zeros(n_feat, dtype=np.float64),
        scaler_scale=np.ones(n_feat, dtype=np.float64),
        model_coef=np.ones((1, n_feat), dtype=np.float64) * 0.1,
        model_intercept=np.array([0.0], dtype=np.float64),
        feature_cols=np.array([f"f_{i}" for i in range(n_feat)]),
        threshold=np.array([0.5], dtype=np.float64),
    )


def test_pvc_first_beat_uses_initial_rr_estimate(monkeypatch, cascade):
    recorded = []
    orig_extract = S.extract_causal_beat_features

    def spy_extract(win_mv, pre_rr_sec, median_rr_sec, fs=C.MODEL_FS):
        recorded.append((pre_rr_sec, median_rr_sec))
        return orig_extract(win_mv, pre_rr_sec, median_rr_sec, fs=fs)

    monkeypatch.setattr(S, "extract_causal_beat_features", spy_extract)
    sig = P.preprocess(synth_ecg("PVC", seed=0)[:2500])
    cascade.screeners.screen(sig)
    assert len(recorded) >= 3
    assert recorded[0] == (pytest.approx(S.INITIAL_RR_SEC), pytest.approx(S.INITIAL_RR_SEC))


def test_pvc_causal_features_invariant_to_future_beats(cascade):
    base = P.preprocess(synth_ecg("NSR", seed=3)[:2500])
    pks = S.detect_qrs_peaks(base, fs=C.MODEL_FS)
    assert len(pks) >= 4
    target_idx = 1
    cutoff = pks[target_idx] + S.POST_BEAT_SAMPLES + 20
    assert cutoff < pks[target_idx + 1]

    # Inject a realistic future PVC-like ectopic beat well after target beat's window
    altered = base.copy()
    t = np.arange(len(altered)) / C.MODEL_FS
    future_t = min(4.2, (pks[-1] + 90) / C.MODEL_FS)
    altered[cutoff:] += 1.6 * np.exp(-0.5 * ((t[cutoff:] - future_t) / 0.045) ** 2)

    pvc_base, _ = cascade.screeners.screen(base)
    pvc_alt, _ = cascade.screeners.screen(altered)
    assert pvc_base.probs[: target_idx + 1] == pytest.approx(pvc_alt.probs[: target_idx + 1], abs=1e-12)


def test_pvc_rr_history_capped_at_eight(monkeypatch, cascade):
    recorded_meds = []
    orig_extract = S.extract_causal_beat_features

    def spy_extract(win_mv, pre_rr_sec, median_rr_sec, fs=C.MODEL_FS):
        recorded_meds.append((pre_rr_sec, median_rr_sec))
        return orig_extract(win_mv, pre_rr_sec, median_rr_sec, fs=fs)

    monkeypatch.setattr(S, "extract_causal_beat_features", spy_extract)
    # 150 bpm -> ~11-12 beats in 5 s, exercising >8 beat history cap
    sig = P.preprocess(synth_ecg("TACHY", seed=1)[:2500])
    pks = S.detect_qrs_peaks(sig, fs=C.MODEL_FS)
    cascade.screeners.screen(sig)
    assert len(pks) > S.RECENT_RR_LIMIT + 1
    # Verify running median for the final evaluated beat matches strictly the last 8 intervals
    valid_pks = [pk for pk in pks if pk >= S.PRE_BEAT_SAMPLES and pk + S.POST_BEAT_SAMPLES <= len(sig)]
    all_rrs = []
    for i, pk in enumerate(pks):
        if pk < S.PRE_BEAT_SAMPLES or pk + S.POST_BEAT_SAMPLES > len(sig):
            continue
        if i > 0:
            all_rrs.append((pk - pks[i - 1]) / C.MODEL_FS)
    expected_last_med = float(np.median(all_rrs[-S.RECENT_RR_LIMIT :]))
    assert len(recorded_meds) == len(valid_pks)
    assert recorded_meds[-1][1] == pytest.approx(expected_last_med, abs=1e-12)


def test_afib_suppressed_with_fewer_than_three_beats(cascade):
    t = np.arange(1800) / C.MODEL_FS
    # Two clean QRS beats in 5 s (24 bpm -> 2 peaks < MIN_AFIB_BEATS)
    rng = np.random.default_rng(7)
    slow_2_beats = (
        1.2 * np.exp(-0.5 * ((t - 1.2) / 0.012) ** 2)
        + 1.2 * np.exp(-0.5 * ((t - 3.7) / 0.012) ** 2)
        + rng.normal(0, 0.001, len(t))
    )
    pks = S.detect_afib_r_peaks(slow_2_beats, fs=C.MODEL_FS)
    assert len(pks) == 2 < S.MIN_AFIB_BEATS
    _, afib = cascade.screeners.screen(slow_2_beats)
    assert afib.detected is False
    assert afib.probability == 0.0
    assert afib.suppressed_by == "INSUFFICIENT_BEATS"


@pytest.mark.parametrize(
    "bad_sig",
    [
        np.zeros(1800, dtype=np.float64),
        np.full(1800, 0.5, dtype=np.float64),
        np.concatenate([np.ones(900), [np.nan], np.ones(899)]),
        np.concatenate([np.ones(900), [np.inf], np.ones(899)]),
    ],
)
def test_zero_flatline_and_nonfinite_cannot_trigger_afib(cascade, bad_sig):
    pvc, afib = cascade.screeners.screen(bad_sig)
    assert pvc.detected is False and pvc.evaluated_beats == 0
    assert afib.detected is False and afib.probability == 0.0
    assert afib.suppressed_by == "INSUFFICIENT_BEATS"


def test_invalid_corrupted_npz_rejected(tmp_path):
    bad_file = tmp_path / "corrupt.npz"
    bad_file.write_bytes(b"not a valid zip archive")
    with pytest.raises(ValueError):
        S._LinearNPZModel(bad_file, 0.5, expected_features=21)

    missing_keys = tmp_path / "missing_keys.npz"
    np.savez(missing_keys, scaler_mean=np.zeros(5))
    with pytest.raises(ValueError, match="missing required keys"):
        S._LinearNPZModel(missing_keys, 0.5)

    wrong_dim = tmp_path / "wrong_dim.npz"
    _save_valid_npz(wrong_dim, 10)
    with pytest.raises(ValueError, match="expected 21"):
        S._LinearNPZModel(wrong_dim, 0.5, expected_features=21)


@pytest.mark.parametrize("bad_kind", ["zero_scale", "nan_mean", "inf_scale", "bad_threshold"])
def test_zero_nan_inf_scaler_rejected(tmp_path, bad_kind):
    p = tmp_path / f"{bad_kind}.npz"
    n = 21
    mean = np.zeros(n, dtype=np.float64)
    scale = np.ones(n, dtype=np.float64)
    coef = np.ones((1, n), dtype=np.float64)
    intercept = np.array([0.0], dtype=np.float64)
    thr = np.array([0.5], dtype=np.float64)
    if bad_kind == "zero_scale":
        scale[3] = 0.0
    elif bad_kind == "nan_mean":
        mean[0] = np.nan
    elif bad_kind == "inf_scale":
        scale[2] = np.inf
    elif bad_kind == "bad_threshold":
        thr[0] = 1.5
    np.savez(
        p,
        scaler_mean=mean,
        scaler_scale=scale,
        model_coef=coef,
        model_intercept=intercept,
        feature_cols=np.array([f"f_{i}" for i in range(n)]),
        threshold=thr,
    )
    with pytest.raises(ValueError):
        S._LinearNPZModel(p, 0.5, expected_features=21)


def test_startup_handles_corrupted_npz(monkeypatch, tmp_path):
    import run_hmi
    import tkinter as tk
    from tkinter import messagebox

    bad_npz = tmp_path / "bad.npz"
    bad_npz.write_bytes(b"corrupted")
    monkeypatch.setattr(C, "AFIB_PATH", bad_npz)
    errors = []

    class DummyRoot:
        def destroy(self):
            pass

    monkeypatch.setattr(tk, "Tk", lambda: DummyRoot())
    monkeypatch.setattr(messagebox, "showerror", lambda title, msg: errors.append((title, msg)))
    monkeypatch.setattr(sys, "argv", ["run_hmi.py", "--mock", "NSR", "--no-voice"])
    rc = run_hmi.main()
    assert rc == 1
    assert errors and "ValueError" in errors[0][1]


@pytest.mark.skipif(not TRAIN_AFIB.exists(), reason="training/ AFib extractor not present")
def test_afib_runtime_features_match_training():
    src = TRAIN_AFIB.read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns = {"np": np, "signal": signal, "Dict": Dict, "List": List, "FS_TARGET": 360}
    names = {
        "butter_bandpass_filter",
        "detect_r_peaks",
        "compute_asi",
        "compute_turning_point_ratio",
        "compute_lempel_ziv",
        "extract_5s_features",
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), str(TRAIN_AFIB), "exec"), ns)

    bp, ext_train = ns["butter_bandpass_filter"], ns["extract_5s_features"]
    for kind in ("NSR", "AFIB", "PVC", "TACHY"):
        raw360 = P.resample_to_model_rate(synth_ecg(kind, fs=500.0, dur=5.0, seed=2))
        sig_bp = bp(raw360, 0.5, 40.0, fs=360, order=2)
        f_train = ext_train(raw360, fs=360)
        f_rt = S.extract_afib_5s_features(sig_bp, fs=360)
        for col in f_train:
            assert f_rt[col] == pytest.approx(f_train[col], rel=1e-12, abs=1e-12), (kind, col)


@pytest.mark.parametrize("rhythm_label,expected_headline", [
    ("VENTRICULAR", "VENTRICULAR (NON-SHOCKABLE)"),
    ("BRADYCARDIA", "BRADYCARDIA (NON-SHOCKABLE)"),
    ("AFIB", "POSSIBLE AFIB (NON-SHOCKABLE)"),
    ("PVC", "PVC DETECTED (NON-SHOCKABLE)"),
    ("BRADY_ASY", "OTHER — NOT CLASSIFIED"),
])
def test_non_shockable_ventricular_and_brady_bypass_tier3(monkeypatch, cascade, rhythm_label, expected_headline):
    from ecg_edge import models as M

    before = dict(cascade.calls)

    def fake_run(sess, feats, names, classes):
        if classes == M.M1_CLASSES:
            return ModelOutput("NON_SHOCKABLE", 0.95, {"NON_SHOCKABLE": 0.95, "SHOCKABLE": 0.05})
        return ModelOutput(rhythm_label, 0.95, {rhythm_label: 0.95})

    monkeypatch.setattr(M, "_run", fake_run)
    r = run_cycle(MockADS1292R("NSR", realtime=False), cascade)
    assert r.decision.headline == expected_headline
    assert cascade.calls["pvc"] == before["pvc"]
    assert cascade.calls["afib"] == before["afib"]
    assert r.pvc is None and r.afib is None


def test_screener_exception_never_becomes_nsr(monkeypatch, cascade):
    from ecg_edge import models as M

    monkeypatch.setattr(
        M,
        "_run",
        lambda sess, feats, names, classes: (
            ModelOutput("NON_SHOCKABLE", 0.95, {"NON_SHOCKABLE": 0.95, "SHOCKABLE": 0.05})
            if classes == M.M1_CLASSES
            else ModelOutput("NSR", 0.95, {"NSR": 0.95})
        ),
    )

    def boom(_sig):
        raise RuntimeError("synthetic screener failure")

    monkeypatch.setattr(cascade.screeners, "screen", boom)
    raw = synth_ecg("NSR", fs=500.0, dur=5.0, seed=0)
    with pytest.raises(RuntimeError, match="synthetic screener failure"):
        process_window(raw, cascade)
