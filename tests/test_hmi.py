"""HMI behaviour (needs tkinter + a display; use xvfb-run on a headless box)."""
import os
import time

import pytest

tk = pytest.importorskip("tkinter")
pytestmark = pytest.mark.skipif(not (os.environ.get("DISPLAY") or os.name == "nt"), reason="no display")

from ecg_edge.acquisition import MockADS1292R


@pytest.fixture(scope="module")
def tk_root():
    root = tk.Tk()
    root.withdraw()
    yield root
    try:
        root.destroy()
    except tk.TclError:
        pass


@pytest.fixture
def win(tk_root):
    top = tk.Toplevel(tk_root)
    yield top
    try:
        if top.winfo_exists():
            top.destroy()
    except tk.TclError:
        pass


def _pump(widget, until, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout and not until():
        widget.update()
        time.sleep(0.01)
    assert until(), "timed out"


def test_start_cycle_idle_start_again(win, cascade):
    from ecg_edge.hmi import ECGApp, IDLE

    adc = MockADS1292R("VF", realtime=False)
    app = ECGApp(win, adc, cascade, voice=None)
    win.update()
    assert app.state == IDLE and adc.start_calls == 0
    app.start_btn.invoke()
    _pump(win, lambda: app.cycles == 1 and app.state == IDLE)
    assert app.banner_var.get() == "VF/VT SHOCKABLE"
    assert len(app.line.get_xdata()) == 1800
    assert str(app.start_btn["state"]) == "normal"
    n = adc.samples_read
    for _ in range(30):
        win.update()
        time.sleep(0.01)
    assert adc.samples_read == n and app.cycles == 1
    app.start_btn.invoke()
    _pump(win, lambda: app.cycles == 2 and app.state == IDLE)
    assert adc.start_calls == 2
    app.exit_app()


def test_start_ignored_while_busy_and_cancel(win, cascade):
    from ecg_edge.hmi import ACQUIRING, ECGApp, IDLE

    adc = MockADS1292R("NSR", realtime=True)
    app = ECGApp(win, adc, cascade, voice=None)
    app.start()
    win.update()
    assert app.state == ACQUIRING and str(app.start_btn["state"]) == "disabled"
    app.start()
    time.sleep(0.5)
    win.update()
    app.cancel_btn.invoke()
    _pump(win, lambda: app.state == IDLE)
    assert app.banner_var.get() == "CANCELLED" and adc.start_calls == 1 and not adc.running
    app.exit_app()


def test_poor_signal_banner(win, cascade):
    from ecg_edge.hmi import ECGApp

    app = ECGApp(win, MockADS1292R("LEADOFF", realtime=False), cascade, voice=None)
    app.start()
    _pump(win, lambda: app.cycles == 1)
    assert "POOR SIGNAL" in app.banner_var.get()
    app.exit_app()


@pytest.mark.parametrize(
    "kind,expected_banner,speech_substr",
    [
        ("BRADY", "BRADYCARDIA (NON-SHOCKABLE)", "bradycardia"),
        ("PVC", "PVC DETECTED (NON-SHOCKABLE)", "premature ventricular"),
        ("AFIB", "POSSIBLE AFIB (NON-SHOCKABLE)", "atrial fibrillation"),
    ],
)
def test_pvc_and_afib_hmi_display_and_voice(win, cascade, kind, expected_banner, speech_substr):
    from ecg_edge.hmi import ECGApp, IDLE

    class SpyVoice:
        def __init__(self):
            self.spoken = []

        def say(self, text):
            self.spoken.append(text)

        def close(self):
            pass

    voice = SpyVoice()
    app = ECGApp(win, MockADS1292R(kind, realtime=False), cascade, voice=voice)
    app.start()
    _pump(win, lambda: app.cycles == 1 and app.state == IDLE)
    assert app.banner_var.get() == expected_banner
    assert speech_substr in app.last_speech.lower()
    assert any(speech_substr in s.lower() for s in voice.spoken)
    app.exit_app()
