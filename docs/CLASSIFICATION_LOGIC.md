# Classification logic (Policy B + 6-Class XGBoost Tier 2)

Models (in `models/`) and verified label maps:

| Model | File | Features | Output id → label |
|---|---|---|---|
| M1 shockable (Tier 1) | `shockable_classifier_candidate.onnx` | 10 (`M1_FEATURES`) | 0 `NON_SHOCKABLE`, 1 `SHOCKABLE` |
| M2 6-class XGBoost (Tier 2) | `arrhythmia_xgboost_6class.onnx` | 69 (`XGB6_FEATURES`) | 0 `NSR`, 1 `TACHY`, 2 `BRADYCARDIA`, 3 `AFIB`, 4 `PVC`, 5 `VENTRICULAR` |
| M2 legacy 4-class (reference) | `arrhythmia_multiclass_4class_candidate.onnx` | 12 (`M2_FEATURES`) | 0 `NSR`, 1 `TACHY`, 2 `BRADY_ASY`, 3 `VENTRICULAR` |

Model 1 and Model 2 run exactly once per Start strictly via ONNX Runtime (`onnxruntime`, zero `xgboost`/`scikit-learn` dependency on Raspberry Pi). Model 3 (`vf_vt_subtype_classifier_candidate.onnx`) is removed from the runtime decision path, and Tier 0 (`ecg_edge/quality.py`) handles flatline / lead-off / rail / artifact rejection before classification.

## HMI output (`ecg_edge/decision.py`)

Exhaustive M1 $\times$ M2 (6-class XGBoost) truth table (12 combinations):

| Rhythm (M2) | Shock (M1) | HMI banner shows | Speech / Voice prompt |
|---|---|---|---|
| NSR | SHOCKABLE | `CONFLICT — NOT CLASSIFIED` | "Model disagreement. No classification. Re-check electrodes and repeat." |
| TACHY | SHOCKABLE | `VF/VT SHOCKABLE` | "Shockable rhythm detected. VF or VT." |
| BRADYCARDIA | SHOCKABLE | `CONFLICT — NOT CLASSIFIED` | "Model disagreement. No classification. Re-check electrodes and repeat." |
| AFIB | SHOCKABLE | `CONFLICT — NOT CLASSIFIED` | "Model disagreement. No classification. Re-check electrodes and repeat." |
| PVC | SHOCKABLE | `CONFLICT — NOT CLASSIFIED` | "Model disagreement. No classification. Re-check electrodes and repeat." |
| VENTRICULAR | SHOCKABLE | `VF/VT SHOCKABLE` | "Shockable rhythm detected. VF or VT." |
| NSR | NON_SHOCKABLE | `NORMAL SINUS RHYTHM` | "Normal sinus rhythm. Non shockable." |
| TACHY | NON_SHOCKABLE | `TACHYCARDIA` | "Tachycardia. Non shockable." |
| BRADYCARDIA | NON_SHOCKABLE | `BRADYCARDIA (NON-SHOCKABLE)` | "Bradycardia detected. Non shockable." |
| AFIB | NON_SHOCKABLE | `POSSIBLE AFIB (NON-SHOCKABLE)` | "Possible atrial fibrillation detected. Non shockable." |
| PVC | NON_SHOCKABLE | `PVC DETECTED (NON-SHOCKABLE)` | "Premature ventricular contractions detected. Non shockable." |
| VENTRICULAR | NON_SHOCKABLE | `VENTRICULAR (NON-SHOCKABLE)` | "Ventricular rhythm, non shockable." |

Legacy 4-class `BRADY_ASY` labels remain mapped in `TABLE` for backward compatibility (`NON_SHOCKABLE + BRADY_ASY` → `OTHER — NOT CLASSIFIED`; `SHOCKABLE + BRADY_ASY` → `CONFLICT — NOT CLASSIFIED`). Signal rejected by the Tier 0 quality gate → `NO RESULT — POOR SIGNAL`. Hardware/timing fault → `NO RESULT — ACQUISITION ERROR`.

## Policy notes

1. **Combined VF/VT Output**: Defibrillator emergency response relies on shockability triage (`VF/VT SHOCKABLE`) rather than unreliable surface-subtyping between coarse VF and rapid VT.
2. **Model 3 Removal**: Model 3 (VF vs VT) is not loaded or executed at runtime.
3. **Asystole vs Bradycardia Separation**: True flatline / disconnected leads are rejected at Tier 0 (`NO RESULT — POOR SIGNAL`) and never inferred as asystole solely from flatline; dedicated `BRADYCARDIA` is separated cleanly as one of the 6 XGBoost classes.
4. **Deterministic Contradiction**: Any discordant prediction between `M1=SHOCKABLE` and non-ventricular / non-rapid rhythms (`NSR`, `BRADYCARDIA`, `AFIB`, `PVC`, `BRADY_ASY`) yields `CONFLICT — NOT CLASSIFIED`.

## 6-Class XGBoost Validation Summary

Trained via `training/research/train_xgboost_6class.py` on **5,943** rate-verified, per-window conditioned 5-second ECG windows across **346 independent patients** (Challenge 2015, VFDB, CUDB, MIT-BIH Arrhythmia, MIT-BIH Atrial Fibrillation Database) using 5-fold patient-disjoint `StratifiedGroupKFold` and **69** polarity-invariant, rate-normalized features:

- **OOF Accuracy:** 82.52% (`0.8253 ± 0.0242`) · **Balanced Accuracy:** 83.23% (`0.8319 ± 0.0189`) · **Macro F1:** 82.38% (`0.8244 ± 0.0210`) · **Weighted F1:** 82.35% · **Macro ROC-AUC:** 0.9688 · **Macro PR-AUC:** 0.8818
- **Per-Class OOF F1:** `BRADYCARDIA` 0.9277 (`sup=588`), `NSR` 0.9027 (`sup=1651`), `VENTRICULAR` 0.8169 (`sup=976`), `TACHY` 0.7872 (`sup=675`), `PVC` 0.7839 (`sup=711`), `AFIB` 0.7247 (`sup=1342`).

## Tier 3 Gated Causal PVC & 5-Second AFib Screening (`ecg_edge/screeners.py`)

When **Tier 1 (M1) = `NON_SHOCKABLE`** and **Tier 2 (M2) ∈ {`NSR`, `TACHY`}**, Tier 3 runs as a secondary causal beat-level PVC and single-window AFib safety net (`models/pvc_beat_lr.npz`, `models/afib_5s_lr.npz`). Protected outputs (`VF/VT SHOCKABLE`, `VENTRICULAR (NON-SHOCKABLE)`, `BRADYCARDIA (NON-SHOCKABLE)`, `POSSIBLE AFIB (NON-SHOCKABLE)`, `PVC DETECTED (NON-SHOCKABLE)`, `OTHER — NOT CLASSIFIED`, `CONFLICT — NOT CLASSIFIED`, and `NO RESULT — POOR SIGNAL`) are never overridden by Tier 3.

### Clinical & Hardware Limitations

- **Advisory Only — Not a Confirmed Diagnosis:** `POSSIBLE AFIB (NON-SHOCKABLE)` is a single-window 5-second prediction and **must not** be interpreted as a confirmed clinical diagnosis of atrial fibrillation.
- **No Clinical or Hardware Validation Yet:** Prospective clinical validation and physical Raspberry Pi 4B + ADS1292R runtime benchmarking for `arrhythmia_xgboost_6class.onnx` and Tier 3 screeners have not been completed.
