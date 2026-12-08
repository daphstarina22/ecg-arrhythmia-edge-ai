# Classification logic (Policy B)

Models (in `models/`) and verified label maps (from `training/final_models/common/data_loader.py` and `train_model2.py`):

| Model | Output id → label |
|---|---|
| M1 shockable | 0 `NON_SHOCKABLE`, 1 `SHOCKABLE` |
| M2 rhythm    | 0 `NSR`, 1 `TACHY`, 2 `BRADY_ASY`, 3 `VENTRICULAR` |

Model 1 and Model 2 run exactly once per Start. Model 3 is removed from the runtime decision path.

## HMI output (`ecg_edge/decision.py`)

Exhaustive M1 $\times$ M2 truth table (8 combinations):

| Rhythm (M2) | Shock (M1) | HMI banner shows | Speech / Voice prompt |
|---|---|---|---|
| NSR | SHOCKABLE | `CONFLICT — NOT CLASSIFIED` | "Model disagreement. No classification. Re-check electrodes and repeat." |
| TACHY | SHOCKABLE | `VF/VT SHOCKABLE` | "Shockable rhythm detected. VF or VT." |
| BRADY_ASY | SHOCKABLE | `CONFLICT — NOT CLASSIFIED` | "Model disagreement. No classification. Re-check electrodes and repeat." |
| VENTRICULAR | SHOCKABLE | `VF/VT SHOCKABLE` | "Shockable rhythm detected. VF or VT." |
| NSR | NON_SHOCKABLE | `NORMAL SINUS RHYTHM` | "Normal sinus rhythm. Non shockable." |
| TACHY | NON_SHOCKABLE | `TACHYCARDIA` | "Tachycardia. Non shockable." |
| BRADY_ASY | NON_SHOCKABLE | `OTHER — NOT CLASSIFIED` | "Other rhythm. Not classified." |
| VENTRICULAR | NON_SHOCKABLE | `VENTRICULAR (NON-SHOCKABLE)` | "Ventricular rhythm, non shockable." |

Signal rejected by the quality gate → `NO RESULT — POOR SIGNAL`. Hardware/timing fault → `NO RESULT — ACQUISITION ERROR`.

## Policy notes

1. **Combined VF/VT Output**: Defibrillator emergency response relies on shockability triage (`VF/VT SHOCKABLE`) rather than unreliable surface-subtyping between coarse VF and rapid VT.
2. **Model 3 Removal**: Model 3 (VF vs VT) is not loaded or executed at runtime.
3. **Bradycardia Handling**: `BRADY_ASY` is excluded from standalone diagnostic display and mapped safely to `OTHER — NOT CLASSIFIED`.
4. **Deterministic Contradiction**: Any discordant prediction between shockability and baseline non-ventricular rhythms (`SHOCKABLE` with `NSR` or `BRADY_ASY`) yields `CONFLICT — NOT CLASSIFIED`.

## Tier Architecture & Protected Policy B Core

- **Tier 1 (Shockability Classification — M1):** Binary ONNX classifier (`NON_SHOCKABLE` / `SHOCKABLE`).
- **Tier 2 (Four-Class Rhythm Classification — M2):** Four-class ONNX classifier (`NSR` / `TACHY` / `BRADY_ASY` / `VENTRICULAR`).
- **Original Policy B Protection:** `VF/VT SHOCKABLE`, `VENTRICULAR (NON-SHOCKABLE)`, `BRADY_ASY` → `OTHER — NOT CLASSIFIED`, `CONFLICT — NOT CLASSIFIED`, and `NO RESULT — POOR SIGNAL` are protected outputs and are never overridden by Tier 3.
- **Bradycardia Handling:** `BRADY_ASY` remains excluded from standalone diagnostic display and mapped safely to `OTHER — NOT CLASSIFIED`.

## Tier 3 Gated Causal PVC & 5-Second AFib Screening (`ecg_edge/screeners.py`)

Tier 3 executes **only** when **Tier 1 (M1) = `NON_SHOCKABLE`** and **Tier 2 (M2) ∈ {`NSR`, `TACHY`}**:

1. **Causal Beat-Level PVC Screener (`models/pvc_beat_lr.npz`)**: Evaluates each detected QRS beat using 30 causal morphological and `pre_rr` features (`threshold = 0.90`, `INITIAL_RR_SEC = 0.833`, `RECENT_RR_LIMIT = 8`, zero future-beat `post_rr` lookahead).
   - If frequent PVCs are detected ($\ge 2$ beats or $\ge 30\%$ of beats), output **`PVC DETECTED (NON-SHOCKABLE)`** and **suppress AFib screening** (`FREQUENT_PVC`, preventing ventricular bigeminy from triggering false AFib alarms).
   - If an isolated PVC is detected without AFib, output **`PVC DETECTED (NON-SHOCKABLE)`**.
2. **5-Second AFib Screener (`models/afib_5s_lr.npz`)**: Requires at least 3 valid R-peaks (`MIN_AFIB_BEATS = 3`; otherwise suppressed as `INSUFFICIENT_BEATS`) and evaluates 21 short-window RR-dispersion, spectral f-band (`3–9 Hz`), and complexity features (`threshold = 0.56`).
   - If positive with no PVCs, output **`POSSIBLE AFIB (NON-SHOCKABLE)`**.
   - If positive alongside 1 isolated PVC, output **`POSSIBLE AFIB + PVC (NON-SHOCKABLE)`**.

### Tier 3 Clinical & Hardware Limitations

- **Advisory Only — Not a Confirmed Diagnosis:** `POSSIBLE AFIB (NON-SHOCKABLE)` is a single-window screening indication and **must not** be interpreted as a confirmed clinical diagnosis of atrial fibrillation.
- **Limited Single-Window AFib Sensitivity:** In the frozen held-out AFDB 5-second evaluation (`afib_5s_test_metrics.json`), single-window global sensitivity was **39.24%** (specificity **78.13%**, **157.45 FP/hr**). Longer multi-window strips are required to confirm suspected AFib.
- **No Clinical or Hardware Validation Yet:** No prospective clinical validation and no physical Raspberry Pi 4B + ADS1292R hardware validation have been established for the Tier 3 PVC/AFib implementation.
