"""Final HMI decision under Policy B + 6-class XGBoost Tier 2.

Exhaustive M1 (shockability) x M2 (6-class XGBoost rhythm) truth table (12 combinations):
    SHOCKABLE     + NSR         -> "CONFLICT — NOT CLASSIFIED"
    SHOCKABLE     + TACHY       -> "VF/VT SHOCKABLE"
    SHOCKABLE     + BRADYCARDIA -> "CONFLICT — NOT CLASSIFIED"
    SHOCKABLE     + AFIB        -> "CONFLICT — NOT CLASSIFIED"
    SHOCKABLE     + PVC         -> "CONFLICT — NOT CLASSIFIED"
    SHOCKABLE     + VENTRICULAR -> "VF/VT SHOCKABLE"
    NON_SHOCKABLE + NSR         -> "NORMAL SINUS RHYTHM"
    NON_SHOCKABLE + TACHY       -> "TACHYCARDIA"
    NON_SHOCKABLE + BRADYCARDIA -> "BRADYCARDIA (NON-SHOCKABLE)"
    NON_SHOCKABLE + AFIB        -> "POSSIBLE AFIB (NON-SHOCKABLE)"
    NON_SHOCKABLE + PVC         -> "PVC DETECTED (NON-SHOCKABLE)"
    NON_SHOCKABLE + VENTRICULAR -> "VENTRICULAR (NON-SHOCKABLE)"

Legacy 4-class BRADY_ASY mappings remain supported for backward compatibility
("BRADY_ASY" + NON_SHOCKABLE -> "OTHER — NOT CLASSIFIED"). Model 3 is removed
from the runtime decision path, and Tier 0 handles flatline / poor signal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .models import ModelOutput
from .screeners import AFibResult, PVCResult

DASH = "—"
NON, SHK = "NON_SHOCKABLE", "SHOCKABLE"

TABLE = {
    (SHK, "NSR"): (
        "CONFLICT",
        f"CONFLICT {DASH} NOT CLASSIFIED",
        "WARNING",
        "Model disagreement. No classification. Re-check electrodes and repeat.",
    ),
    (SHK, "TACHY"): (
        "CLASSIFIED",
        "VF/VT SHOCKABLE",
        "CRITICAL",
        "Shockable rhythm detected. VF or VT.",
    ),
    (SHK, "BRADYCARDIA"): (
        "CONFLICT",
        f"CONFLICT {DASH} NOT CLASSIFIED",
        "WARNING",
        "Model disagreement. No classification. Re-check electrodes and repeat.",
    ),
    (SHK, "AFIB"): (
        "CONFLICT",
        f"CONFLICT {DASH} NOT CLASSIFIED",
        "WARNING",
        "Model disagreement. No classification. Re-check electrodes and repeat.",
    ),
    (SHK, "PVC"): (
        "CONFLICT",
        f"CONFLICT {DASH} NOT CLASSIFIED",
        "WARNING",
        "Model disagreement. No classification. Re-check electrodes and repeat.",
    ),
    (SHK, "BRADY_ASY"): (
        "CONFLICT",
        f"CONFLICT {DASH} NOT CLASSIFIED",
        "WARNING",
        "Model disagreement. No classification. Re-check electrodes and repeat.",
    ),
    (SHK, "VENTRICULAR"): (
        "CLASSIFIED",
        "VF/VT SHOCKABLE",
        "CRITICAL",
        "Shockable rhythm detected. VF or VT.",
    ),
    (NON, "NSR"): (
        "CLASSIFIED",
        "NORMAL SINUS RHYTHM",
        "NORMAL",
        "Normal sinus rhythm. Non shockable.",
    ),
    (NON, "TACHY"): (
        "CLASSIFIED",
        "TACHYCARDIA",
        "WARNING",
        "Tachycardia. Non shockable.",
    ),
    (NON, "BRADYCARDIA"): (
        "CLASSIFIED",
        "BRADYCARDIA (NON-SHOCKABLE)",
        "WARNING",
        "Bradycardia detected. Non shockable.",
    ),
    (NON, "AFIB"): (
        "CLASSIFIED",
        "POSSIBLE AFIB (NON-SHOCKABLE)",
        "WARNING",
        "Possible atrial fibrillation detected. Non shockable.",
    ),
    (NON, "PVC"): (
        "CLASSIFIED",
        "PVC DETECTED (NON-SHOCKABLE)",
        "WARNING",
        "Premature ventricular contractions detected. Non shockable.",
    ),
    (NON, "BRADY_ASY"): (
        "CLASSIFIED",
        f"OTHER {DASH} NOT CLASSIFIED",
        "WARNING",
        "Other rhythm. Not classified.",
    ),
    (NON, "VENTRICULAR"): (
        "CLASSIFIED",
        "VENTRICULAR (NON-SHOCKABLE)",
        "WARNING",
        "Ventricular rhythm, non shockable.",
    ),
}


@dataclass
class Decision:
    status: str                    # CLASSIFIED | CONFLICT | POOR_SIGNAL | ERROR
    headline: str                  # exactly what the HMI shows in the big banner
    severity: str                  # NORMAL | WARNING | CRITICAL | INVALID
    speech: str
    details: str = ""
    notes: List[str] = field(default_factory=list)


def decide(
    m1: ModelOutput,
    m2: ModelOutput,
    m3: Optional[ModelOutput] = None,
    pvc: Optional[PVCResult] = None,
    afib: Optional[AFibResult] = None,
) -> Decision:
    shock, rhythm = m1.label, m2.label
    row = TABLE.get((shock, rhythm))
    if row is None:
        why = f"Unrecognized model output: shock={shock}, rhythm={rhythm}"
        return Decision(
            "CONFLICT",
            f"CONFLICT {DASH} NOT CLASSIFIED",
            "WARNING",
            "Model disagreement. No classification. Re-check electrodes and repeat.",
            _details(m1, m2),
            [why],
        )

    status, headline, severity, speech = row
    notes = []
    if status == "CONFLICT":
        notes.append(f"Shockability model says {shock}, rhythm model says {rhythm}")
        return Decision(status, headline, severity, speech, _details(m1, m2), notes)

    if shock == NON and rhythm == "AFIB":
        notes.append("6-class XGBoost 5s AFib prediction (confirm on longer strip; not a confirmed clinical diagnosis).")
    elif shock == NON and rhythm == "BRADYCARDIA":
        notes.append("Bradycardia predicted by 6-class XGBoost; Tier 0 signal quality checks flatline/lead-off.")

    # Tier 3 gated PVC / AFib refinement only for NON_SHOCKABLE + (NSR or TACHY)
    if shock == NON and rhythm in ("NSR", "TACHY"):
        if pvc is not None and pvc.frequent:
            headline = "PVC DETECTED (NON-SHOCKABLE)"
            severity = "WARNING"
            speech = "Premature ventricular contractions detected. Non shockable."
            notes.append(
                f"PVC beat screener: {pvc.pvc_count}/{pvc.evaluated_beats} ectopic beats "
                f"(max p={pvc.max_prob:.0%}); AFib suppressed to avoid bigeminy confounding."
            )
        elif afib is not None and afib.detected:
            if pvc is not None and pvc.detected:
                headline = "POSSIBLE AFIB + PVC (NON-SHOCKABLE)"
                speech = "Possible atrial fibrillation with premature ventricular contraction. Non shockable."
                notes.append(
                    f"PVC beat screener: {pvc.pvc_count}/{pvc.evaluated_beats} beat(s) (max p={pvc.max_prob:.0%})."
                )
            else:
                headline = "POSSIBLE AFIB (NON-SHOCKABLE)"
                speech = "Possible atrial fibrillation detected. Non shockable."
            severity = "WARNING"
            notes.append(
                f"5s AFib screener p={afib.probability:.0%} (thr {afib.threshold:.0%}; confirm on longer strip)."
            )
        elif pvc is not None and pvc.detected:
            headline = "PVC DETECTED (NON-SHOCKABLE)"
            severity = "WARNING"
            speech = "Premature ventricular contraction detected. Non shockable."
            notes.append(
                f"PVC beat screener: {pvc.pvc_count}/{pvc.evaluated_beats} beat(s) (max p={pvc.max_prob:.0%})."
            )

    return Decision(status, headline, severity, speech, _details(m1, m2, pvc=pvc, afib=afib), notes)


def _details(
    m1: ModelOutput,
    m2: ModelOutput,
    m3: Optional[ModelOutput] = None,
    pvc: Optional[PVCResult] = None,
    afib: Optional[AFibResult] = None,
) -> str:
    parts = [f"M1 {m1.label} ({m1.confidence:.0%})", f"M2 {m2.label} ({m2.confidence:.0%})"]
    if pvc is not None and pvc.evaluated_beats > 0:
        parts.append(f"PVC {pvc.pvc_count}/{pvc.evaluated_beats} (max {pvc.max_prob:.0%})")
    if afib is not None:
        if afib.suppressed_by:
            parts.append(f"AFib gated ({afib.suppressed_by})")
        else:
            parts.append(f"AFib {afib.probability:.0%}")
    return "  |  ".join(parts)


def poor_signal(reason: str) -> Decision:
    return Decision(
        "POOR_SIGNAL",
        f"NO RESULT {DASH} POOR SIGNAL",
        "INVALID",
        "Poor signal. Check electrode contact and press Start.",
        reason,
    )


def error(msg: str) -> Decision:
    return Decision(
        "ERROR",
        f"NO RESULT {DASH} ACQUISITION ERROR",
        "INVALID",
        "Acquisition error. Check connections and press Start.",
        msg,
    )
