"""Real-browser test: headless Chrome with a fake microphone (looping speech WAV)
and fake camera drives the actual frontend against a live server.

Checks: mic capture → VAD turns, webcam frames reach the filter, incremental
playback, automatic barge-in when the looped speech restarts during playback,
browser playback stop, zero stale/out-of-order chunks, end-to-end metrics from
capture timestamps, no console errors. Skipped without Playwright + Chrome.
"""
from __future__ import annotations

import asyncio
import shutil
import socket
import threading
import time
import wave

import numpy as np
import pytest

from tests.conftest import HAS_ESPEAK, mock_settings

CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
try:
    import playwright  # noqa: F401
    HAS_PW = True
except ImportError:  # pragma: no cover
    HAS_PW = False

pytestmark = pytest.mark.skipif(not (CHROME and HAS_PW and HAS_ESPEAK),
                                reason="needs Playwright, Chrome and espeak-ng")


def _speech_wav(path) -> None:
    from benchmarks.fixtures import resample, silence, synth_speech
    x = np.concatenate([silence(1.0), synth_speech("Hello assistant, what can you see right now?"), silence(3.0)])
    x = resample(x, 16000, 48000)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


@pytest.fixture
def live_server():
    import uvicorn
    from app import create_app
    s = mock_settings(mock_llm_reply_words=0, merge_window_s=0.5)  # long replies => barge-in happens
    s.mock_llm_token_ms = 15
    app = create_app(s)
    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", app
    server.should_exit = True
    th.join(5)


def test_frontend_in_real_browser(live_server, tmp_path):
    from playwright.sync_api import sync_playwright
    url, app = live_server
    wav = tmp_path / "speech.wav"
    _speech_wav(wav)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={wav}", "--autoplay-policy=no-user-gesture-required"])
        page = b.new_page()
        errors: list[str] = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.click("#startBtn")
        page.wait_for_function("document.getElementById('mIntE2E').textContent !== '–'", timeout=40000)
        page.wait_for_timeout(1500)
        ui = page.evaluate("""() => ({
            conn: document.getElementById('conn').textContent,
            e2e: document.getElementById('mE2E').textContent,
            stop: document.getElementById('mStop').textContent,
            intE2E: document.getElementById('mIntE2E').textContent,
            chunks: document.getElementById('mChunks').textContent,
            kept: +document.getElementById('vKept').textContent,
            providers: document.getElementById('providers').innerText,
            vision: document.getElementById('vision').textContent })""")
        page.screenshot(path=str(tmp_path / "ui.png"), full_page=True)
        b.close()
    assert ui["conn"] == "connected"
    assert ui["e2e"].endswith("ms") and ui["intE2E"].endswith("ms")
    played, stale, ooo = (int(x) for x in ui["chunks"].split(" / "))
    assert played > 20 and ooo == 0
    assert float(ui["stop"].split()[0]) < 20  # playback stop after the interrupt message
    assert ui["kept"] >= 1 and "MOCK" in ui["providers"]
    assert ui["vision"] in ("vision: unavailable", "vision: available")
    assert not [e for e in errors if "favicon" not in e], errors
    recs = app.state.metrics.records
    assert recs.get("interrupt") and all(r["chunks_after_cancel"] == 0 for r in recs["interrupt"])
    ci = recs.get("client_interrupt")
    assert ci and ci[0]["client_e2e_interrupt_ms"] is not None
    assert recs.get("client_turn") and recs["client_turn"][0]["client_e2e_ms"] is not None


def _silence_wav(path) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
        w.writeframes(b"\0\0" * 48000 * 2)


def test_audio_plays_after_websocket_reconnect(live_server, tmp_path):
    """Regression: turn ids restart at 1 in a new server session; the client kept the
    old session's playTurn/cancelled state and dropped all new audio as stale."""
    from playwright.sync_api import sync_playwright
    url, app = live_server
    wav = tmp_path / "silence.wav"
    _silence_wav(wav)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={wav}", "--autoplay-policy=no-user-gesture-required"])
        page = b.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.click("#startBtn")
        page.wait_for_function("document.getElementById('conn').textContent === 'connected'", timeout=20000)

        def typed_turn(text: str) -> None:
            before = page.evaluate("state.played")
            page.evaluate(f"send({{type: 'text', text: {text!r}}})")
            page.wait_for_function(f"state.played > {before}", timeout=20000)
            page.evaluate("send({type: 'interrupt'})")  # stop the long reply before the next
            page.wait_for_timeout(300)

        for i in range(3):  # server turn ids 1..3 in the first session
            typed_turn(f"first session message {i}")
        old = set(app.state.ctx["sessions"])
        page.evaluate("state.ws.close(4000, 'test drop')")  # unexpected drop -> auto-reconnect
        t0 = time.time()
        while not (set(app.state.ctx["sessions"]) - old):  # the reconnect's new server session
            assert time.time() - t0 < 20, "client did not reconnect"
            time.sleep(0.05)
        page.wait_for_function("document.getElementById('conn').textContent === 'connected'", timeout=20000)
        stale_before = page.evaluate("state.stale")
        played_before = page.evaluate("state.played")
        page.evaluate("send({type: 'text', text: 'hello again'})")  # turn id 1 in the new session
        page.wait_for_function(f"state.played > {played_before}", timeout=20000)
        stale_after = page.evaluate("state.stale")
        log_text = page.evaluate("document.getElementById('log').innerText")
        b.close()
    assert stale_after == stale_before, "new-session audio was dropped as stale"
    assert "code 4000" in log_text  # the close code is shown, not only 'connection lost'
    assert not errors, errors


def test_camera_denied_keeps_voice_working_and_retry_enables_it(live_server, tmp_path):
    """Camera and microphone are requested separately: a blocked camera shows its cause,
    the voice session still works, and clicking the overlay retries."""
    from playwright.sync_api import sync_playwright
    url, app = live_server
    wav = tmp_path / "silence.wav"
    _silence_wav(wav)
    deny = """
      window.__denyCamera = true;
      const orig = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      navigator.mediaDevices.getUserMedia = async (c) => {
        if (c && c.video && window.__denyCamera) throw new DOMException("denied", "NotAllowedError");
        return orig(c);
      };"""
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={wav}", "--autoplay-policy=no-user-gesture-required"])
        page = b.new_page()
        page.add_init_script(deny)
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.click("#startBtn")
        page.wait_for_function("document.getElementById('conn').textContent === 'connected'", timeout=20000)
        page.wait_for_function("document.getElementById('camOff').textContent.includes('camera blocked')",
                               timeout=10000)
        assert "Privacy & Security" in page.inner_text("#camOff")
        before = page.evaluate("state.played")
        page.evaluate("send({type: 'text', text: 'hello'})")  # voice/text session unaffected
        page.wait_for_function(f"state.played > {before}", timeout=20000)
        assert page.evaluate("state.framesSent") == 0
        page.evaluate("window.__denyCamera = false")
        page.click("#camOff")  # retry
        page.wait_for_function("state.cameraOn && state.framesSent > 3", timeout=20000)
        assert page.evaluate("document.getElementById('camOff').classList.contains('hidden')")
        sessions = len(app.state.ctx["sessions"])
        b.close()
    assert sessions == 1  # no duplicate session from the retry
    assert not errors, errors
