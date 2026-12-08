"""ONNX model wrappers with explicit, tested label mappings.

Label mappings (verified against training/final_models/common/data_loader.py,
train_model2.py and the Model-3 extraction script):
  M1 class id: 0 = NON_SHOCKABLE, 1 = SHOCKABLE
  M2 class id: 0 = NSR, 1 = TACHY, 2 = BRADY_ASY, 3 = VENTRICULAR
  M3 class id: 0 = VT,  1 = VF (offline research / benchmark only)

Under Policy B, Model 3 is removed from the runtime decision path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort

from . import config as C
from .features import M1_FEATURES, M2_FEATURES, features_m1_m2
from .screeners import AFibResult, PVCResult, Tier3Screeners

M1_CLASSES = ("NON_SHOCKABLE", "SHOCKABLE")
M2_CLASSES = ("NSR", "TACHY", "BRADY_ASY", "VENTRICULAR")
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
    probs = {classes[i]: float(pd[i]) for i in range(len(classes))}
    label = max(probs, key=probs.get)
    # cross-check: the model's own argmax label must agree with ours
    assert classes[int(out[0][0])] == label or abs(max(probs.values()) - sorted(probs.values())[-2]) < 1e-6, \
        "ONNX label / probability mismatch - label map is wrong"
    return ModelOutput(label, probs[label], probs)


class Cascade:
    """M1 + M2 run once per Start; Model 3 removed; Tier 3 PVC/AFib gated downstream."""

    def __init__(self):
        for p in (C.M1_PATH, C.M2_PATH, C.PVC_PATH, C.AFIB_PATH):
            if not p.exists():
                raise FileNotFoundError(f"model file missing: {p}")
        self.s1, self.s2 = _session(C.M1_PATH), _session(C.M2_PATH)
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
        m1 = _run(self.s1, f12, M1_FEATURES, M1_CLASSES); self.calls["m1"] += 1
        m2 = _run(self.s2, f12, M2_FEATURES, M2_CLASSES); self.calls["m2"] += 1
        m3: Optional[ModelOutput] = None
        pvc: Optional[PVCResult] = None
        afib: Optional[AFibResult] = None
        if m1.label == "NON_SHOCKABLE" and m2.label in ("NSR", "TACHY"):
            pvc, afib = self.screeners.screen(window360)
            self.calls["pvc"] += 1
            if afib.suppressed_by is None:
                self.calls["afib"] += 1
        return m1, m2, m3, {"m1_m2": f12, "pvc": pvc, "afib": afib}
