"""ONNX I/O contract + label-map checks."""
import numpy as np
import onnxruntime as ort

from ecg_edge import config as C
from ecg_edge.features import M1_FEATURES, M2_FEATURES, M3_FEATURES, XGB6_FEATURES, extract_xgb6_features
from ecg_edge.models import M1_CLASSES, M2_CLASSES, M2_LEGACY_CLASSES, M3_CLASSES
from ecg_edge.preprocessing import preprocess
from ecg_edge.simulator import synth_ecg


def test_shapes_and_outputs():
    for path, feats, classes in (
        (C.M1_PATH, M1_FEATURES, M1_CLASSES),
        (C.M2_PATH, M2_FEATURES, M2_LEGACY_CLASSES),
        (C.M3_PATH, M3_FEATURES, M3_CLASSES),
    ):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        n = s.get_inputs()[0].shape[1]
        assert n == len(feats)
        assert [o.name for o in s.get_outputs()] == ["output_label", "output_probability"]
        out = s.run(None, {"X": np.zeros((1, n), np.float32)})
        assert set(out[1][0].keys()) == set(range(len(classes)))
        assert abs(sum(out[1][0].values()) - 1.0) < 1e-4

    # Active 6-class XGBoost ONNX model
    s6 = ort.InferenceSession(str(C.M2_XGB6_PATH), providers=["CPUExecutionProvider"])
    in_name = s6.get_inputs()[0].name
    n6 = s6.get_inputs()[0].shape[1]
    assert n6 == len(XGB6_FEATURES) == 69
    assert [o.name for o in s6.get_outputs()] == ["label", "probabilities"]
    out6 = s6.run(None, {in_name: np.zeros((1, n6), np.float32)})
    assert len(out6[1][0]) == len(M2_CLASSES) == 6
    assert abs(float(np.sum(out6[1][0])) - 1.0) < 1e-4


def test_label_maps_match_training_constants():
    assert M1_CLASSES == ("NON_SHOCKABLE", "SHOCKABLE")
    assert M2_CLASSES == ("NSR", "TACHY", "BRADYCARDIA", "AFIB", "PVC", "VENTRICULAR")
    assert M2_LEGACY_CLASSES == ("NSR", "TACHY", "BRADY_ASY", "VENTRICULAR")
    assert M3_CLASSES == ("VT", "VF")


def test_onnx_label_equals_argmax_of_probabilities(cascade):
    rng = np.random.default_rng(0)
    in1 = cascade.s1.get_inputs()[0].name
    for _ in range(50):
        lab, prob = cascade.s1.run(None, {in1: rng.normal(0, 1, (1, 10)).astype(np.float32)})
        p = prob[0]
        assert int(lab[0]) == max(p, key=p.get)

    in2 = cascade.s2.get_inputs()[0].name
    for _ in range(50):
        lab, prob = cascade.s2.run(None, {in2: rng.normal(0, 1, (1, len(XGB6_FEATURES))).astype(np.float32)})
        p = prob[0]
        assert int(lab[0]) == int(np.argmax(p))


def test_xgb6_features_finite_and_ordered(cascade):
    for kind in ("NSR", "TACHY", "BRADY", "PVC", "AFIB", "VF", "VT"):
        w = preprocess(synth_ecg(kind, fs=500.0, dur=5.0, seed=1))
        feats = extract_xgb6_features(w)
        assert list(feats.keys()) == list(XGB6_FEATURES)
        assert all(np.isfinite(float(feats[k])) for k in XGB6_FEATURES)
        in2 = cascade.s2.get_inputs()[0].name
        vec = np.array([[feats[k] for k in XGB6_FEATURES]], dtype=np.float32)
        lab, prob = cascade.s2.run(None, {in2: vec})
        assert int(lab[0]) == int(np.argmax(prob[0]))
        assert abs(float(np.sum(prob[0])) - 1.0) < 1e-4


def test_xgb6_handles_degenerate_inputs_safely():
    # Even before Tier 0 quality gate catches flatline/short inputs, feature extractor stays finite
    for arr in (np.zeros(1800), np.full(1800, 0.01), np.zeros(120)):
        feats = extract_xgb6_features(arr)
        assert list(feats.keys()) == list(XGB6_FEATURES)
        assert all(np.isfinite(float(feats[k])) for k in XGB6_FEATURES)


def test_runtime_has_no_heavy_ml_imports():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    forbidden = {"xgboost", "sklearn", "scikit-learn", "joblib", "wfdb", "lightgbm", "shap"}
    for py in list((root / "ecg_edge").glob("*.py")) + [root / "run_hmi.py"]:
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (py, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, (py, node.module)


def test_tier3_npz_screener_contracts(cascade):
    assert C.PVC_PATH.exists() and C.AFIB_PATH.exists()
    assert len(cascade.screeners.pvc_model.cols) == 30
    assert len(cascade.screeners.afib_model.cols) == 21
    assert cascade.screeners.pvc_threshold == C.P_PVC_BEAT_THRESHOLD
    assert cascade.screeners.afib_threshold == C.P_AFIB_THRESHOLD
