"""ONNX model wrappers with explicit, tested label mappings.

Label mappings:
  M1 class id: 0 = NON_SHOCKABLE, 1 = SHOCKABLE
  M2 (XGBoost 6-class ONNX) class id:
      0 = NSR, 1 = TACHY, 2 = BRADYCARDIA, 3 = AFIB, 4 = PVC, 5 = VENTRICULAR
  M2 legacy 4-class id: 0 = NSR, 1 = TACHY, 2 = BRADY_ASY, 3 = VENTRICULAR
  M3 class id: 0 = VT,  1 = VF (offline research / benchmark only)

Under Policy B, Model 3 is removed from the runtime decision path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort

from . import config as C
from .features import M1_FEATURES, XGB6_FEATURES, extract_xgb6_features, features_m1_m2
from .screeners import AFibResult, PVCResult, Tier3Screeners

M1_CLASSES = ("NON_SHOCKABLE", "SHOCKABLE")
M2_CLASSES = ("NSR", "TACHY", "BRADYCARDIA", "AFIB", "PVC", "VENTRICULAR")
M2_LEGACY_CLASSES = ("NSR", "TACHY", "BRADY_ASY", "VENTRICULAR")
M3_CLASSES = ("VT", "VF")


@dataclass
class ModelOutput:
    label: str
    confidence: float
    probs: Dict[str, float]


def _session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def _run(sess, feats: Dict[str, float], names, classes) -> ModelOutput:
    x = np.array([[feats[n] for n in names]], dtype=np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: x})
    pd = out[1][0]
    if len(pd) != len(classes):
        raise ValueError(f"ONNX probability output length {len(pd)} != expected {len(classes)}")
    probs = {classes[i]: float(pd[i]) for i in range(len(classes))}
    if not all(np.isfinite(p) for p in probs.values()):
        raise ValueError("ONNX model produced non-finite probabilities")
    label = max(probs, key=probs.get)
    # cross-check: the model's own argmax label must agree with ours
    assert classes[int(out[0][0])] == label or abs(max(probs.values()) - sorted(probs.values())[-2]) < 1e-6, \
        "ONNX label / probability mismatch - label map is wrong"
    return ModelOutput(label, probs[label], probs)


class Cascade:
    """M1 (shockable gate) + M2 (6-class XGBoost ONNX) run once per Start; M3 removed."""

    def __init__(self):
        for p in (C.M1_PATH, C.M2_XGB6_PATH, C.PVC_PATH, C.AFIB_PATH):
            if not p.exists():
                raise FileNotFoundError(f"model file missing: {p}")
        self.s1, self.s2 = _session(C.M1_PATH), _session(C.M2_XGB6_PATH)
        self.s3 = None
        self.screeners = Tier3Screeners(
            pvc_path=C.PVC_PATH,
            afib_path=C.AFIB_PATH,
            pvc_threshold=C.P_PVC_BEAT_THRESHOLD,
            afib_threshold=C.P_AFIB_THRESHOLD,
        )
        self.calls = {"m1": 0, "m2": 0, "m3": 0, "pvc": 0, "afib": 0}      # test hook

    def classify(self, window360: np.ndarray):
        f12 = features_m1_m2(window360)
        fx6 = extract_xgb6_features(window360, m12_feats=f12)
        m1 = _run(self.s1, f12, M1_FEATURES, M1_CLASSES); self.calls["m1"] += 1
        m2 = _run(self.s2, fx6, XGB6_FEATURES, M2_CLASSES); self.calls["m2"] += 1
        m3: Optional[ModelOutput] = None
        pvc: Optional[PVCResult] = None
        afib: Optional[AFibResult] = None
        if m1.label == "NON_SHOCKABLE" and m2.label in ("NSR", "TACHY"):
            pvc, afib = self.screeners.screen(window360)
            self.calls["pvc"] += 1
            if afib.suppressed_by is None:
                self.calls["afib"] += 1
        return m1, m2, m3, {"m1_m2": f12, "xgb6": fx6, "pvc": pvc, "afib": afib}
