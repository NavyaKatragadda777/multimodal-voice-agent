# Real-Time Multimodal Voice Agent (Sub-500 ms Video-to-Speech Streaming)

A browser voice assistant that listens through the microphone and watches through the webcam. It detects speech with Silero VAD, filters video to the informative frames, answers with streamed speech, and stops instantly when you talk over it. Everything runs on asyncio + WebSockets, with swappable local or API model adapters.

**Read first:** [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) — design, methodology, results and limitations. Then [`reports/results/`](reports/results/) for the raw measurement files.

*Development history, kept for transparency:* [`AUDIT_REPORT.md`](AUDIT_REPORT.md) (audit of the pre-upgrade baseline) · [`CHANGES_V3.md`](CHANGES_V3.md) · [`FIX_SUMMARY.md`](FIX_SUMMARY.md) · [`HANDOFF_FIX_REPORT.md`](HANDOFF_FIX_REPORT.md). **These predate the real-model measurements and their latency figures are superseded by the technical report.**

> **Status, plainly.**
> * **Every provider real, measured on an M1 MacBook Air (8 GB):** Silero VAD, Moonshine ASR, Piper TTS and `llama3.2:1b` on Ollama (100% on GPU). These are the project's first all-`REAL` benchmark runs; earlier figures in the git history used a token simulator for the LLM.
> * **TTFAB from the last voiced audio: 733 ms median / 740 ms mean** (`latency_real_hist3`, n=20, adaptive endpoint + speculative turns). **The sub-500 ms target is not met on this hardware.**
> * **The bottleneck is LLM prompt prefill, not the pipeline.** Endpoint 240 ms, ASR 49 ms, TTS first byte 87 ms — together ~380 ms. LLM first token is 291 ms with a 3-turn history window and **626 ms with the default 8-turn window**; §12.6 of the report traces this to prefix-cache invalidation in `ConversationManager`.
> * **Barge-in: 65.7 ms end to end** in Chrome against a real streaming LLM, with 0 stale and 0 out-of-order chunks. Comfortably inside the 150 ms requirement.
> * **Not run against real models:** the OpenAI-compatible adapters and faster-whisper (no API key, no CUDA on this machine). The RTX 4090 path in `configs/mac_plus_rtx4090.env` is configured but unmeasured.

---

## Architecture (summary)
```mermaid
flowchart LR
  B[Browser: AudioWorklet PCM + capture ts, canvas JPEG] <-->|WebSocket| S
  subgraph S[Session (asyncio)]
    V[Silero VAD<br/>start · pause · resume · end] --> T[Turn: ASR ‖ vision → LLM stream → phrase chunker → TTS → turn-tagged audio]
    F[Frame filter → bounded buffer → background VLM captions] --> T
    V -- pause 160 ms --> SP[speculative turn, output gated until endpoint]
    V -- speech while audible --> BI[barge-in: cancel token → notify → cancel tasks]
  end
```
Key techniques (details in the report):
* **Speculative turns.** The pipeline starts at a 160 ms pause; its output is released only when the endpoint is confirmed.
* **Adaptive endpoint.** It uses speaker pause statistics, learning from cut-offs, and a continuation-word cue, and is evaluated against fixed thresholds.
* **Continuation merge.** A barge-in right after a reply starts is treated as the user continuing; their words are merged into the next turn.
* **Honest providers.** No silent mocks, no heuristic "vision", and the providers actually used are recorded per turn.
* **True clocks.** End-to-end latency is measured from the last voiced audio sample's capture time to playback start.

## Quick start (CPU, fully local speech)
```bash
cd multimodal_voice_agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt install espeak-ng                  # fallback TTS + benchmark speech (macOS: brew install espeak-ng)
python scripts/download_models.py           # Silero VAD + Moonshine ASR + Piper voice (PyPI / GitHub releases)
cp .env.example .env                        # configure an LLM (and optionally a VLM), see below
python app.py                               # open http://localhost:8000 and click "Start session"
```
Browsers allow microphone and camera access only on `localhost` or HTTPS.

Before the first run, and whenever behaviour changes between runs, check the environment:
```bash
python scripts/download_models.py --verify  # are the model files complete? (--force repairs)
python scripts/setup_env.py --model qwen2.5vl:3b   # verify Ollama + model + vision, write .env
python scripts/doctor.py                    # venv, packages, models, Ollama, which settings come from shell vs .env
python scripts/ollama_probe.py --model qwen2.5vl:3b   # measure your model server (text/image latency, contention)
```
Ready-made profiles are in `configs/`: `mac_m1_8gb.env` (everything local) and `mac_plus_rtx4090.env` (models on a GPU server). See `HANDOFF_FIX_REPORT.md` for why the LLM/VLM coordination settings exist.

Without an LLM configured, the app runs with a **labelled mock LLM**: a yellow banner says so, and every metric is tagged `MOCK`. Without a VLM, the UI shows **"vision: unavailable"**, and the assistant says it cannot see.

## Configuring real models
| Stage | Options (`.env`) | Default selection |
|---|---|---|
| ASR | `faster_whisper` (CUDA float16 / CPU int8), `sherpa_moonshine`, `sherpa_whisper`, `sherpa_streaming`, `openai` | CUDA → faster-whisper; CPU → Moonshine |
| LLM | `ollama` (native, images), `openai_compat` (OpenAI, vLLM, llama.cpp, Groq …) | `auto` from `LLM_BASE_URL` / key |
| VLM | `ollama`, `openai_compat`, `none` | enabled only when configured explicitly |
| TTS | `openai` (streamed PCM), `piper` (local neural), `espeak` | API key → Piper → espeak |

**Fully local on a GPU box (target: RTX 4090):**
```bash
ollama pull llama3.1:8b && ollama pull qwen2.5vl:7b
# .env
DEVICE=cuda
ASR_PROVIDER=faster_whisper   ASR_MODEL=small.en          # weights download from Hugging Face on first start
LLM_BASE_URL=http://localhost:11434   LLM_MODEL=llama3.1:8b
VLM_PROVIDER=ollama   VLM_BASE_URL=http://localhost:11434   VLM_MODEL=qwen2.5vl:7b
# or a single vision LLM:  LLM_MODEL=qwen2.5vl:7b  LLM_VISION=true
```
**Hosted API:** `LLM_API_KEY=...  LLM_MODEL=gpt-4o-mini  VLM_PROVIDER=openai_compat  TTS_PROVIDER=openai  ASR_PROVIDER=openai`.

Check the GPU and stack compatibility (it installs nothing): `python scripts/check_gpu.py`.

**Mock policy:** `ALLOW_MOCK=true` lets the app *start* with a labelled mock when no real provider exists. `FALLBACK_TO_MOCK=false` (the default) means a real provider that fails produces an **error**, never a mock reply presented as real.

## Docker
```bash
docker compose up --build                          # CPU: local ASR/TTS, LLM/VLM from .env
docker compose --profile local-llm up --build      # + Ollama container
docker compose --profile gpu up --build            # CUDA 12 + cuDNN 9 image + Ollama on GPU (nvidia-container-toolkit)
```
> The Dockerfile and compose file were updated and the requirements resolve (`pip install --dry-run`). **The images were not built:** the build environment had no Docker daemon.

## Using the app
1. Click **Start session** and allow the microphone and camera; audio-only is used if the camera is denied.
2. Speak. The pills show *user speaking*, *pause (speculating)*, *thinking* and *assistant speaking*, plus the vision status.
3. The panel shows the transcript, the visual context and any VLM answer, the streamed reply, and the providers used for this turn.
4. The latency panel shows **end-to-end TTFAB** (browser clock), the server breakdown, the endpoint used, **end-to-end interruption**, playback stop time, and stale/out-of-order chunk counters.
5. Talk over the assistant to barge in, or use **Interrupt**. You can also type a message instead of speaking.
6. Errors (for example "language model unavailable", or an HTTP 500 from the LLM) appear in a red banner.

Live metrics: `GET /api/metrics` (real and mock measurements kept separate) and `/api/metrics.csv`.

## Benchmarks
```bash
python -m benchmarks.run_all                           # suite with .env providers + SUMMARY.md
python -m benchmarks.run_all --mock                    # + all-mock reference runs (separate files)
python -m benchmarks.latency_test --iterations 20      # TTFAB from last voiced audio (in-process)
python -m benchmarks.latency_test --ws ws://127.0.0.1:8000/ws --iterations 20   # real WebSocket, client clock
python -m benchmarks.interruption_test --iterations 20
python -m benchmarks.browser_benchmark --url http://127.0.0.1:8000 --turns 20  # headless Chrome e2e
python -m benchmarks.endpoint_eval                     # latency vs. cut-off study
python -m benchmarks.frame_filter_benchmark            # captured/processed/kept/retention
python -m benchmarks.profiling --mode configured       # CPU / RAM / GPU under load
```
Result files are named by provenance: `*_real` (every provider real), `*_mixed`, `*_mock`. To measure the HTTP streaming and cancellation path without a model, start `python -m benchmarks.fake_llm_server` and set `LLM_SIMULATED=true`. Results are then labelled `simulated_http … [MOCK]`.

### Results on an M1 MacBook Air, 8 GB — all providers real (`REAL`)
ASR Moonshine · LLM `llama3.2:1b` on Ollama, 100% on GPU, `num_ctx` 2048 · TTS Piper · VAD Silero. n = 20 per run, medians.

| | TTFAB | LLM first token | Endpoint | ASR | TTS |
|---|---|---|---|---|---|
| `latency_real_hist3` (`MAX_HISTORY_TURNS=3`) | **733** | **291** | 240 | 49 | 87 |
| `latency_real_clean` (default 8-turn window) | 1055 | 626 | 240 | 64 | 103 |

Changing only the history window halves LLM first-token time and cuts TTFAB variance from 214 ms to 65 ms (stdev). See `TECHNICAL_REPORT.md` §12.6.

| Measured in a real browser session (headphones, 3 turns) | |
|---|---|
| End-to-end TTFAB, browser clock | 945 ms |
| **Endpoint decision → first audio byte** | **0.8 ms** |
| **Barge-in, speech onset → playback stopped** | **65.7 ms** |
| Stale / out-of-order audio chunks | 0 / 0 |
| Frames: sent / kept / discarded | 331 / 25 / 92.3 % |

The 0.8 ms figure is the point of the speculative design: by the time the endpoint is confirmed, the reply has already been generated and synthesized, and the audio is simply released.

> **Provenance note.** The latency runs above were taken with `VISION_LLM_MODEL` disabled. Three of the five benchmark prompts in `benchmarks/harness.py` match `is_visual_question()`, and routing them to a second Ollama model on an 8 GB machine causes model eviction and reload between turns (30 s first-token timeouts). Vision is exercised separately in the demo and by `scripts/compare_models.py --image`.

## Tests
```bash
pytest -v          # 192 tests
```
The suite covers VAD, ingestion, the frame filter (including small-object retention), conversation and chunking, the endpoint policy and speculative turns, barge-in and continuation merge. It runs the adapters against a real HTTP server imitating OpenAI and Ollama (streaming, timeouts, HTTP 500, disconnects, JPEG and WAV payloads, cancellation observed by the server). It also covers the real Moonshine ASR (WER on LibriSpeech), real Piper TTS (including cancellation), concurrent users, disconnects, and a headless-Chrome test of the real frontend. Tests skip automatically when espeak-ng, the models, or Playwright/Chrome are missing.

## Known limitations
* **Sub-500 ms TTFAB is not met on this hardware** (733 ms median). The cause is isolated, not unexplained: LLM prompt prefill, traced to prefix-cache invalidation by the sliding conversation window (report §12.6). The pipeline around it accounts for only ~380 ms.
* **8 GB is the practical ceiling.** The machine cannot hold two Ollama models plus ASR, TTS, a browser and the benchmark harness. Vision routing was therefore disabled during the latency runs, and three contended runs are retained but excluded from every claim (report §12.1).
* **faster-whisper and the OpenAI-compatible adapters were never run** — no CUDA on this machine, no API key. They are implemented and protocol-tested against a fake HTTP server, nothing more.
* **The RTX 4090 path is configured but unmeasured** (`configs/mac_plus_rtx4090.env`).
* **A context-size defect affects image turns**: the vision model inherits the text model's `num_ctx` unless `VISION_LLM_NUM_CTX` is set (report §12.7).
* Silence-based endpointing cannot be both fast and safe (`endpoint_eval`). Even fixed 400 ms cuts off 37.5% of hesitant utterances in the synthetic corpus. Continuation merge recovers from cut-offs at the cost of a brief false start.
* The speech and endpointing corpus is synthetic (espeak-ng); results should be re-measured on recorded human speech.
* The streaming Zipformer is fast but weak, and empty on synthetic speech, so it is not the default.
* Barge-in has no speaker verification: use headphones or keep echo cancellation on.
* Single process; models are shared and serialised per instance under concurrency (`profiling_results.json`).
* Docker images were not built — the build environment had no Docker daemon.

## Project layout
```
app.py, session.py, config.py         server, per-connection orchestrator, settings
ingestion/  audio_stream, video_stream, vad (Silero + events), endpointing (adaptive policy)
vision/     frame_filter (global + local change, sharper upgrade), visual_context (captions, VQA)
inference/  llm_client (OpenAI-compat, Ollama), vlm_client, conversation, providers (selection policy)
speech/     asr (faster-whisper, sherpa, OpenAI), tts (Piper, OpenAI, espeak), audio_streamer
interruption/ barge_in (CancelToken, TurnManager, speculative gate)
benchmarks/ latency, interruption, browser, endpoint_eval, frame filter, profiling, fake_llm_server, run_all
frontend/   index.html, style.css, app.js
scripts/    download_models.py, check_gpu.py
tests/      192 tests (+ fake_servers.py)
reports/    results/ (current, provenance-labelled), archive_v1_mock_results/, benchmark_report_template.md
```
