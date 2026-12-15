"""The Ollama probe script, run against the fake Ollama whose behaviour is known:
one slot (requests serialised) and image prefill that cancelling cannot stop."""
import subprocess
import sys
import json

from tests.fake_ollama import Costs, FakeOllama


def test_probe_measures_and_interprets_contention(tmp_path):
    with FakeOllama(Costs(image_s=0.6, prefill_s=0.1, token_s=0.005)) as fo:
        out = tmp_path / "probe.json"
        r = subprocess.run([sys.executable, "scripts/ollama_probe.py", "--url", fo.url, "--model",
                            "qwen2.5vl:3b", "--repeats", "1", "--out", str(out)],
                           capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads(out.read_text())
    assert res["measured"] and res["text_ttft_s"] < 0.4 and res["image_ttft_s"] > 0.6
    assert res["caption_total_s"] > 0.6
    interp = res["interpretation"]
    assert interp["caption_delays_text_by_s"] > 0.3
    assert interp["requests_serialised"] is True
    assert interp["cancel_frees_server"] is False  # the fake's prefill is uninterruptible


def test_compare_models_runs_and_reports(tmp_path):
    from benchmarks.fixtures import scene_image
    img = tmp_path / "frame.jpg"
    img.write_bytes(scene_image(1, 0))
    with FakeOllama(Costs(image_s=0.05, prefill_s=0.02, token_s=0.002), models=("gemma3:1b", "qwen2.5vl:3b")) as fo:
        out = tmp_path / "cmp.json"
        r = subprocess.run([sys.executable, "scripts/compare_models.py", "--url", fo.url, "--models", "gemma3:1b",
                            "qwen2.5vl:3b", "--num-ctx", "2048", "--image", str(img), "--expect", "two|2",
                            "--out", str(out)], capture_output=True, text=True, timeout=120)
        bodies = list(fo.bodies)
    assert r.returncode == 0, r.stderr
    res = json.loads(out.read_text())
    assert res["measured"] and [m["model"] for m in res["models"]] == ["gemma3:1b", "qwen2.5vl:3b"]
    for m in res["models"]:
        assert m["cold_prompt_ttft_ms"] > 0 and len(m["turns"]) == 6 and m["checks_passed"].endswith("/4")
        assert m["image"]["check"] is False  # the fake server's canned reply has no finger count
    assert all(b["options"].get("num_ctx") == 2048 for b in bodies if b.get("messages"))
    later = [b for b in bodies if b.get("stream") and any("What is my name?" in str(x) for x in b["messages"])]
    assert any("My name is Navya" in str(b["messages"]) for b in later)  # history is sent
