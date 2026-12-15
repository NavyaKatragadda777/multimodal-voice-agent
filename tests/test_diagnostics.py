"""Diagnostics: event-loop stall detection, interpreter guard, doctor script."""
import asyncio
import json
import subprocess
from pathlib import Path
import sys
import time

import pytest

from diagnostics import LoopLagMonitor, check_python, describe_close, environment_report


async def test_loop_lag_monitor_detects_a_blocked_loop():
    mon = LoopLagMonitor(interval_s=0.02, warn_ms=150)
    mon.start()
    await asyncio.sleep(0.1)
    time.sleep(0.4)  # a synchronous call blocking the event loop (e.g. under swap)
    await asyncio.sleep(0.1)
    await mon.stop()
    assert mon.stalls >= 1 and mon.max_lag_ms >= 300


def test_python_guard():
    check_python((3, 11, 18))
    with pytest.raises(SystemExit, match="too old"):
        check_python((3, 9, 6))


def test_close_codes_and_environment_report():
    assert "keepalive" in describe_close(1011) and describe_close(None) == "unknown"
    env = environment_report()
    assert env["executable"] == sys.executable and "sherpa_onnx" in env["packages"]


def test_doctor_reports_setting_sources(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "LLM_MODEL": "from-shell", "HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "scripts/doctor.py", "--json", "--port", "1"], capture_output=True,
                       text=True, timeout=60, env=env)
    rep = json.loads(r.stdout)
    assert rep["settings"]["LLM_MODEL"] == {"value": "from-shell", "source": "shell"}
    assert any(c["check"] == "python version" for c in rep["checks"])


def test_dotenv_is_loaded_normally_but_not_in_tests(tmp_path):
    """A developer .env (LLM_VISION=true, RUN_MODE=real ...) changed test outcomes."""
    import os, shutil
    root = Path(__file__).resolve().parents[1]
    shutil.copy(root / "config.py", tmp_path / "config.py")
    (tmp_path / ".env").write_text("LLM_VISION=true\nLLM_MODEL=from-dotenv\n")
    code = "import config; s = config.Settings.from_env(); print(config.ENV_FILE_LOADED, s.llm_vision, s.llm_model)"
    base = {k: v for k, v in os.environ.items() if k not in ("VOICE_AGENT_SKIP_DOTENV", "LLM_VISION", "LLM_MODEL")}
    normal = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=base,
                            capture_output=True, text=True, timeout=30)
    isolated = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                              env=base | {"VOICE_AGENT_SKIP_DOTENV": "1"}, capture_output=True, text=True, timeout=30)
    assert normal.stdout.split() == ["True", "True", "from-dotenv"], normal.stderr
    assert isolated.stdout.split() == ["False", "False", "gpt-4o-mini"], isolated.stderr
    assert os.environ.get("VOICE_AGENT_SKIP_DOTENV") == "1"  # set by conftest for this suite


async def test_watchdog_names_the_code_that_blocks_the_loop():
    mon = LoopLagMonitor(interval_s=0.02, warn_ms=100)
    mon.start()
    await asyncio.sleep(0.1)

    def heavy_synchronous_work():  # e.g. model inference called without to_thread
        time.sleep(0.5)

    heavy_synchronous_work()
    await asyncio.sleep(0.1)
    await mon.stop()
    assert mon.blocked_stacks, "no stack captured"
    assert "heavy_synchronous_work" in mon.blocked_stacks[-1]["stack"]
