"""Full truth table of the HMI decision logic (Policy B)."""
import itertools

import pytest

from ecg_edge.decision import DASH, decide
from ecg_edge.models import ModelOutput
from ecg_edge.screeners import AFibResult, PVCResult


def mo(label, c=0.9): return ModelOutput(label, c, {label: c})


EXPECTED_TABLE = {
    ("SHOCKABLE", "NSR"): ("CONFLICT", f"CONFLICT {DASH} NOT CLASSIFIED"),
    ("SHOCKABLE", "TACHY"): ("CLASSIFIED", "VF/VT SHOCKABLE"),
    ("SHOCKABLE", "BRADY_ASY"): ("CONFLICT", f"CONFLICT {DASH} NOT CLASSIFIED"),
    ("SHOCKABLE", "VENTRICULAR"): ("CLASSIFIED", "VF/VT SHOCKABLE"),
    ("NON_SHOCKABLE", "NSR"): ("CLASSIFIED", "NORMAL SINUS RHYTHM"),
    ("NON_SHOCKABLE", "TACHY"): ("CLASSIFIED", "TACHYCARDIA"),
    ("NON_SHOCKABLE", "BRADY_ASY"): ("CLASSIFIED", f"OTHER {DASH} NOT CLASSIFIED"),
    ("NON_SHOCKABLE", "VENTRICULAR"): ("CLASSIFIED", "VENTRICULAR (NON-SHOCKABLE)"),
}


@pytest.mark.parametrize("shock,rhythm", list(EXPECTED_TABLE))
def test_exhaustive_eight_rows(shock, rhythm):
    expected_status, expected_headline = EXPECTED_TABLE[(shock, rhythm)]
    d = decide(mo(shock), mo(rhythm))
    assert d.status == expected_status
    assert d.headline == expected_headline


def test_exhaustive_combinations_count():
    assert len(EXPECTED_TABLE) == 8
    combinations = list(itertools.product(["NON_SHOCKABLE", "SHOCKABLE"],
                                          ["NSR", "TACHY", "BRADY_ASY", "VENTRICULAR"]))
    assert len(combinations) == 8
    for shock, rhythm in combinations:
        assert (shock, rhythm) in EXPECTED_TABLE


@pytest.mark.parametrize("shock,rhythm", [("SHOCKABLE", "NSR"), ("SHOCKABLE", "BRADY_ASY")])
def test_conflict_notes_and_voice(shock, rhythm):
    d = decide(mo(shock), mo(rhythm))
    assert d.status == "CONFLICT"
    assert d.severity == "WARNING"
    assert "Model disagreement" in d.speech
    assert len(d.notes) == 1
    assert shock in d.notes[0] and rhythm in d.notes[0]


def test_ventricular_non_shockable_properties():
    d = decide(mo("NON_SHOCKABLE"), mo("VENTRICULAR"))
    assert d.status == "CLASSIFIED"
    assert d.headline == "VENTRICULAR (NON-SHOCKABLE)"
    assert d.severity == "WARNING"
    assert "non shockable" in d.speech.lower()


def test_tier3_pvc_and_afib_gating():
    pvc_freq = PVCResult(evaluated_beats=6, pvc_count=3, max_prob=0.98, detected=True, frequent=True)
    pvc_one = PVCResult(evaluated_beats=6, pvc_count=1, max_prob=0.95, detected=True, frequent=False)
    pvc_none = PVCResult(evaluated_beats=6, pvc_count=0, max_prob=0.10, detected=False, frequent=False)
    afib_pos = AFibResult(probability=0.88, threshold=0.56, detected=True, n_beats=7, hr_bpm=92.0, rr_cv=0.22)
    afib_neg = AFibResult(probability=0.12, threshold=0.56, detected=False, n_beats=6, hr_bpm=72.0, rr_cv=0.03)

    # Frequent PVC overrides NSR/TACHY and wins over AFib
    d1 = decide(mo("NON_SHOCKABLE"), mo("NSR"), pvc=pvc_freq, afib=afib_pos)
    assert d1.headline == "PVC DETECTED (NON-SHOCKABLE)" and d1.severity == "WARNING"

    # AFib positive without frequent PVC
    d2 = decide(mo("NON_SHOCKABLE"), mo("TACHY"), pvc=pvc_none, afib=afib_pos)
    assert d2.headline == "POSSIBLE AFIB (NON-SHOCKABLE)" and d2.severity == "WARNING"

    # Isolated PVC + AFib
    d3 = decide(mo("NON_SHOCKABLE"), mo("NSR"), pvc=pvc_one, afib=afib_pos)
    assert d3.headline == "POSSIBLE AFIB + PVC (NON-SHOCKABLE)"

    # Isolated PVC without AFib
    d4 = decide(mo("NON_SHOCKABLE"), mo("NSR"), pvc=pvc_one, afib=afib_neg)
    assert d4.headline == "PVC DETECTED (NON-SHOCKABLE)"

    # Clean NSR stays NORMAL SINUS RHYTHM
    d5 = decide(mo("NON_SHOCKABLE"), mo("NSR"), pvc=pvc_none, afib=afib_neg)
    assert d5.headline == "NORMAL SINUS RHYTHM" and d5.severity == "NORMAL"

    # Shockable, Ventricular, and Bradycardia NEVER overridden by Tier 3
    assert decide(mo("SHOCKABLE"), mo("TACHY"), pvc=pvc_freq, afib=afib_pos).headline == "VF/VT SHOCKABLE"
    assert decide(mo("NON_SHOCKABLE"), mo("VENTRICULAR"), pvc=pvc_freq, afib=afib_pos).headline == "VENTRICULAR (NON-SHOCKABLE)"
    assert decide(mo("NON_SHOCKABLE"), mo("BRADY_ASY"), pvc=pvc_freq, afib=afib_pos).headline == f"OTHER {DASH} NOT CLASSIFIED"
