"""Model path resolution, model download/repair, provider selection reporting and
Ollama startup verification (unit + mock-provider integration tests).

Reported (v4, Mac): "ASR sherpa_moonshine unavailable: <path>" and "TTS piper
unavailable: no .onnx voice in <dir>": the model folders were missing/incomplete,
and download_models.py treated any existing folder as installed, so re-running it
never repaired them.
"""
from __future__ import annotations

import importlib.util
import os
import tarfile
from pathlib import Path

import pytest

from config import PROJECT_ROOT, Settings
from inference.providers import ProviderConfigError, build_providers
from speech.model_files import ModelNotFound, missing_files, resolve_model_dir
from tests.conftest import mock_settings
from tests.fake_ollama import FakeOllama


def fake_piper(d: Path) -> Path:
    d.mkdir(parents=True)
    (d / "en_US-test.onnx").write_bytes(b"x")
    (d / "tokens.txt").write_text("a 1\n")
    (d / "espeak-ng-data").mkdir()
    return d


# ---------------------------------------------------------------- resolution
def test_complete_incomplete_nested_and_missing_dirs(tmp_path):
    ok = fake_piper(tmp_path / "voice")
    assert resolve_model_dir(str(ok), "piper") == ok

    empty = tmp_path / "vits-piper-en_US-amy-low"
    empty.mkdir()
    with pytest.raises(ModelNotFound) as e:
        resolve_model_dir(str(empty), "piper")
    msg = str(e.value)
    assert "incomplete: missing *.onnx, tokens.txt, espeak-ng-data" in msg
    assert "download_models.py --only piper --force" in msg

    outer = tmp_path / "outer"
    inner = fake_piper(outer / "vits-piper-en_US-amy-low")  # archive extracted into same-named dir
    assert resolve_model_dir(str(outer), "piper") == inner

    with pytest.raises(ModelNotFound, match="does not exist"):
        resolve_model_dir(str(tmp_path / "nope"), "moonshine")
    link = tmp_path / "dangling"
    link.symlink_to(tmp_path / "gone")
    with pytest.raises(ModelNotFound, match="broken symlink"):
        resolve_model_dir(str(link), "moonshine")


def test_model_path_is_project_relative_whatever_the_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = Settings()
    assert s.model_path("vits-piper-en_US-amy-low") == str(PROJECT_ROOT / "models" / "vits-piper-en_US-amy-low")
    assert s.model_path(str(tmp_path / "abs")) == str(tmp_path / "abs")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert s.model_path("~/m") == str(tmp_path / "m")
    s.models_dir = "my_models"  # relative MODELS_DIR: under the project, not the cwd
    assert s.model_path("x") == str(PROJECT_ROOT / "my_models" / "x")


# ---------------------------------------------------------------- download/repair
def load_downloader(models: Path):
    spec = importlib.util.spec_from_file_location("dl", PROJECT_ROOT / "scripts" / "download_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.MODELS = models
    return mod


def test_incomplete_model_is_not_reported_ok_and_force_repairs_it(tmp_path, capsys):
    models = tmp_path / "models"
    models.mkdir()
    dl = load_downloader(models)
    name = dl.ASSETS["piper"][1]
    (models / name).mkdir()  # the state seen on the Mac: folder present, no voice
    assert dl.sherpa("piper", verify=True) is False
    assert "INCOMPLETE" in capsys.readouterr().out
    assert dl.sherpa("piper") is False  # without --force nothing is touched
    assert (models / name).exists() and missing_files(models / name, "piper")

    src = fake_piper(tmp_path / "src" / name)
    arc = tmp_path / f"{name}.tar.bz2"
    with tarfile.open(arc, "w:bz2") as t:
        t.add(src, arcname=name)
    assert dl.sherpa("piper", force=True, archive=arc) is True
    assert not missing_files(models / name, "piper")
    assert (models / f"{name}.broken").exists()  # the old folder is kept aside, not deleted
    assert dl.sherpa("piper", verify=True) is True


def test_incomplete_archive_is_never_installed(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    dl = load_downloader(models)
    name = dl.ASSETS["piper"][1]
    bad = tmp_path / "src" / name
    bad.mkdir(parents=True)
    (bad / "tokens.txt").write_text("a 1\n")
    arc = tmp_path / "bad.tar.bz2"
    with tarfile.open(arc, "w:bz2") as t:
        t.add(bad, arcname=name)
    with pytest.raises(RuntimeError, match="incomplete"):
        dl.sherpa("piper", archive=arc)
    assert not (models / name).exists()  # nothing half-installed


# ---------------------------------------------------------------- selection report
async def test_fallback_is_reported_as_fallback(tmp_path):
    empty = tmp_path / "piper"
    empty.mkdir()
    # vlm_explicit=False: Settings.from_env() sets it from the developer's .env
    # (VLM_PROVIDER/VLM_BASE_URL), which must not leak into this "nothing configured" case
    s = mock_settings(asr_provider="mock", llm_provider="auto", llm_base_url="https://api.openai.com/v1",
                      llm_api_key="", tts_provider="auto", piper_model_dir=str(empty), vlm_provider="auto",
                      vlm_explicit=False)
    p = await build_providers(s, warmup=False)
    sel = p.describe()["selection"]
    tts = sel["tts"]
    assert tts["status"].startswith("fallback: preferred piper unavailable") or tts["status"] == "MOCK"
    assert any("incomplete: missing" in r for r in tts["reasons"])
    assert "piper" not in tts["active"]  # espeak (or mock) is never labelled as Piper
    assert sel["llm"]["status"] == "MOCK"
    assert any("LLM_PROVIDER=auto found no LLM" in r for r in sel["llm"]["reasons"])
    assert any("VLM_PROVIDER=auto" in r for r in sel["vlm"]["reasons"])


async def test_full_failure_reason_survives_long_model_paths(tmp_path):
    """Regression (macOS): the reason was cut at 160 characters, and long temp/model
    paths pushed "incomplete: missing …" and the fix command out of the selection."""
    deep = tmp_path / ("d" * 120) / ("e" * 80)
    piper = deep / "piper"
    piper.mkdir(parents=True)
    moon = deep / "moonshine-missing"
    s = mock_settings(asr_provider="sherpa_moonshine", sherpa_moonshine_dir=str(moon),
                      tts_provider="auto", piper_model_dir=str(piper))
    p = await build_providers(s, warmup=False)
    sel = p.describe()["selection"]
    tts_reason = next(r for r in sel["tts"]["reasons"] if "TTS piper unavailable" in r)
    assert str(piper) in tts_reason and "incomplete: missing *.onnx, tokens.txt, espeak-ng-data" in tts_reason
    assert "download_models.py --only piper --force" in tts_reason
    assert sel["tts"]["status"].startswith("fallback") or sel["tts"]["status"] == "MOCK"
    assert "piper" not in sel["tts"]["active"]
    asr_reason = next(r for r in sel["asr"]["reasons"] if "ASR sherpa_moonshine unavailable" in r)
    assert str(moon) in asr_reason and "does not exist" in asr_reason
    assert "download_models.py --only moonshine --force" in asr_reason


# ---------------------------------------------------------------- Ollama verification
def ollama_cfg(url: str, **over):
    base = dict(llm_provider="ollama", llm_base_url=url, llm_model="qwen2.5vl:3b", llm_vision=True,
                vlm_provider="ollama", vlm_base_url=url, vlm_model="qwen2.5vl:3b", asr_provider="mock",
                tts_provider="mock", health_interval_s=0)
    base.update(over)
    return mock_settings(**base)


async def test_ollama_model_verified_with_vision_capability():
    with FakeOllama() as fo:
        p = await build_providers(ollama_cfg(fo.url), warmup=True)
    assert p.llm.vision and p.vlm is not None and p.vision_via == "vlm"
    assert any("verified (capabilities: completion, vision)" in n for n in p.notes)


async def test_missing_ollama_model_fails_a_real_run_with_the_fix():
    with FakeOllama(models=("llama3.2:1b",)) as fo:
        with pytest.raises(ProviderConfigError, match=r"ollama pull qwen2.5vl:3b"):
            await build_providers(ollama_cfg(fo.url, run_mode="real", asr_provider="auto",
                                             tts_provider="auto"), warmup=True)


async def test_text_only_model_never_receives_images():
    with FakeOllama(models=("llama3.2:1b",), capabilities=("completion",)) as fo:
        p = await build_providers(ollama_cfg(fo.url, llm_model="llama3.2:1b", vlm_model="llama3.2:1b"),
                                  warmup=True)
    assert p.llm.vision is False and p.vlm is None and not p.vision_available
    assert any("has no vision capability" in n for n in p.notes)


async def test_unreachable_ollama_is_reported_not_mocked():
    s = ollama_cfg("http://127.0.0.1:9", vlm_provider="none")
    p = await build_providers(s, warmup=True)
    assert p.llm is not None and not p.llm.info.mock  # still the real adapter: errors stay explicit
    assert any("Ollama not reachable" in n for n in p.notes)
    with pytest.raises(ProviderConfigError, match="not reachable"):
        await build_providers(ollama_cfg("http://127.0.0.1:9", vlm_provider="none", run_mode="real",
                                         asr_provider="auto", tts_provider="auto"), warmup=True)


def complete_models(root: Path) -> Path:
    """Minimal model directories that satisfy the production completeness check
    (the same SPECS the loaders use): structure only, no weights are downloaded."""
    from speech.model_files import SPECS
    root.mkdir(parents=True)
    fake_piper(root / "vits-piper-en_US-amy-low")
    moon = root / "sherpa-onnx-moonshine-tiny-en-int8"
    moon.mkdir()
    for alternatives in SPECS["moonshine"][0]:
        (moon / alternatives[0]).write_bytes(b"x")
    (root / "silero_vad.onnx").write_bytes(b"x")
    assert not missing_files(moon, "moonshine") and not missing_files(root / "vits-piper-en_US-amy-low", "piper")
    return root


def run_setup(*args):
    import subprocess, sys
    return subprocess.run([sys.executable, "scripts/setup_env.py", *map(str, args)],
                          capture_output=True, text=True, timeout=60)


def read_env(path: Path) -> dict:
    return dict(l.split("=", 1) for l in path.read_text().splitlines() if "=" in l and not l.startswith("#"))


def test_setup_env_writes_a_verified_env(tmp_path):
    models = complete_models(tmp_path / "models")
    with FakeOllama() as fo:
        out = tmp_path / ".env"
        r = run_setup("--url", fo.url, "--out", out, "--models-dir", models)
        assert r.returncode == 0, r.stdout + r.stderr
        env = read_env(out)
        assert env["LLM_PROVIDER"] == "ollama" and env["LLM_MODEL"] == "qwen2.5vl:3b"
        assert env["LLM_BASE_URL"] == fo.url
        assert env["LLM_VISION"] == "true" and env["VLM_MODEL"] == "qwen2.5vl:3b"
        assert env["RUN_MODE"] == "real" and env["ALLOW_MOCK"] == "false"
        assert env["ASR_PROVIDER"] == "sherpa_moonshine" and env["TTS_PROVIDER"] == "piper"
        assert env["MODELS_DIR"] == str(models.resolve())
        r2 = run_setup("--url", fo.url, "--model", "nope:1b", "--out", out, "--models-dir", models)
    assert r2.returncode != 0 and "ollama pull nope:1b" in r2.stderr + r2.stdout
    assert read_env(out)["LLM_MODEL"] == "qwen2.5vl:3b"  # a failed run leaves the good .env alone


def test_setup_env_fails_when_local_models_are_missing(tmp_path):
    models = tmp_path / "models"
    (models / "vits-piper-en_US-amy-low").mkdir(parents=True)  # present but empty, as seen on the Mac
    with FakeOllama() as fo:
        out = tmp_path / ".env"
        r = run_setup("--url", fo.url, "--out", out, "--models-dir", models)
    text = r.stdout + r.stderr
    assert r.returncode == 1
    assert "FAIL ASR (Moonshine)" in text and "does not exist" in text
    assert "FAIL TTS (Piper)" in text and "incomplete: missing" in text
    assert "FAIL Silero VAD" in text and "download_models.py --force" in text
    assert not out.exists()  # nothing written: missing models are never reported as installed


def test_setup_env_text_plus_vision_routing(tmp_path):
    models = complete_models(tmp_path / "models")
    with FakeOllama(models=("gemma3:1b", "qwen2.5vl:3b"),
                    caps_by_model={"gemma3:1b": ("completion",)}) as fo:
        out = tmp_path / ".env"
        r = run_setup("--url", fo.url, "--model", "gemma3:1b", "--vision-model", "qwen2.5vl:3b",
                      "--out", out, "--models-dir", models)
        assert r.returncode == 0, r.stdout + r.stderr
        env = read_env(out)
        assert env["LLM_MODEL"] == "gemma3:1b" and env["LLM_VISION"] == "false"
        assert env["VISION_LLM_MODEL"] == "qwen2.5vl:3b" and env["VLM_PROVIDER"] == "none"
        bad = run_setup("--url", fo.url, "--model", "qwen2.5vl:3b", "--vision-model", "gemma3:1b",
                        "--out", tmp_path / "x.env", "--models-dir", models)
    assert bad.returncode != 0 and "no vision capability" in bad.stdout + bad.stderr
