# Audit Report: `multimodal_voice_agent` (pre-upgrade baseline)

Audit date: 2026-12-13. Baseline snapshot: git commit `baseline` in the project folder.
Scope: every Python module, the frontend (HTML/CSS/JS), requirements, Docker files, all tests, the benchmark scripts and their CSV/JSON output, README and `.env.example`.

Baseline test run: `pytest -v` → **45 passed, 0 failed, 0 skipped, 49.8 s**. No test hung. The slowest tests were dominated by long mock replies and by waiting out estimated playback (`test_playback_done_after_estimated_playback` 9.8 s, `test_multiple_turns_after_interrupt` 5.8 s).

---

## 1. Existing functionality
| Area | Module(s) | State |
|---|---|---|
| WebSocket server, static UI, health/metrics API | `app.py` | Working |
| Mic ingestion (PCM16 16 kHz), gap/malformed accounting | `ingestion/audio_stream.py` | Working |
| Video ingestion (bounded, drop-oldest, threaded decode) | `ingestion/video_stream.py` | Working |
| Silero VAD (ONNX, no torch) + energy fallback, hysteresis, pre-roll | `ingestion/vad.py` | Working |
| Frame filter: rate gate, dHash, colour histogram, mean diff, keep-alive, bounded buffer | `vision/frame_filter.py` | Working, with limitations (§5) |
| Background captioning cache | `vision/visual_context.py` | Working, but only with a mock/heuristic VLM |
| LLM adapters (OpenAI-compatible SSE, mock, fallback) | `inference/llm_client.py` | OpenAI-compat path **never exercised** |
| VLM adapters (OpenAI-compatible, *heuristic*, fallback) | `inference/vlm_client.py` | Heuristic used in every run |
| ASR adapters (faster-whisper, OpenAI, mock) | `speech/asr.py` | Real paths **never exercised** |
| TTS adapters (OpenAI PCM stream, espeak-ng, mock) | `speech/tts.py` | espeak real; OpenAI never exercised |
| Turn-tagged audio framing | `speech/audio_streamer.py` | Working |
| Barge-in: CancelToken, TurnManager, playback-window tracking | `interruption/barge_in.py`, `session.py` | Working with mocks |
| Orchestrator (ASR ‖ vision → LLM → phrase chunker → TTS) | `session.py` | Working |
| Browser client | `frontend/*` | Working (verified in headless Chrome) |
| Benchmarks (latency, interruption, frames, profiling, run_all) | `benchmarks/*` | Working; all ASR/LLM results were mock |
| Docker CPU/GPU, compose with Ollama profile | `Dockerfile`, `docker-compose.yml` | **Never built** |

## 2. Working components (verified with real computation)
* Silero VAD on real (synthetic) speech; 0.11 ms per 32 ms window.
* Frame filter timing and discard rates on synthetic sequences.
* espeak-ng TTS streaming from the subprocess's stdout.
* WebSocket transport, chunk ordering, turn-id stale-chunk gate, browser playback flush (0.2 ms).
* Cancellation mechanics against mock producers (35 ms server total).

## 3. Mock components
| Component | Mock | Impact |
|---|---|---|
| ASR | `MockASR` returns `[mock transcript …]` | No speech understanding at all |
| LLM | `MockLLM` templated text with simulated time to first token | TTFAB numbers are partly simulated |
| VLM | `HeuristicVLM`: brightness, dominant colour and sharpness | **Not visual understanding.** It cannot answer "what is the person holding". This violates the upgrade brief. |
| TTS (benchmarks) | `MockTTS` tone babble | Replaced by espeak in some runs |

## 4. Broken or incorrect behaviour
| # | Severity | Finding |
|---|---|---|
| B1 | **High** | **Silent mock substitution.** `FallbackLLM`, `FallbackASR`, `FallbackTTS` and `FallbackVLM` switch to a mock on error with only a log line. The UI keeps showing the *primary* provider's label, so a mock reply can be presented as real. |
| B2 | **High** | **Heuristic presented as a VLM.** `HeuristicVLM` is labelled `vlm`, and its text ("the view is moderately lit…") is injected as "Visual context". The mock LLM then says "On camera, …". |
| B3 | **High** | **The TTFAB clock starts too late.** `ttfab_ms` starts at the VAD `speech_end` *decision*, which comes after the 400 ms silence wait. `ttfab_from_last_voice_ms` uses the server *arrival* time of the last voiced window, so it excludes client capture buffering and uplink. Browser `client_ttfab_ms` starts at the `speech_end` event. **No metric starts at the actual end of speech on the client clock.** |
| B4 | Medium | The audio protocol carries no capture timestamps, so true end-to-end latency (last voiced sample → playback start) cannot be computed. |
| B5 | Medium | Endpointing is a fixed 400 ms silence. There is no adaptation and no evaluation of false termination. |
| B6 | Medium | ASR runs only after endpointing (`speech_end`), so its latency is fully serial with the endpoint wait. There is no speculative or streaming path. |
| B7 | Medium | Barge-in has only been tested against in-process mock generators. Cancelling a real HTTP stream (socket teardown) and a thread-bound neural TTS was never tested. |
| B8 | Medium | Frame filter uses *global* mean difference, so a small localized change (an object held up in one part of the frame) can be discarded as "similar". There is no test for that case. |
| B9 | Low | `vision_mode=direct` attaches frames to every turn, with no visual-question detection. Caption mode cannot answer specific questions unless the caption already covers the answer. |
| B10 | Low | Interim ASR re-decodes the whole utterance every interval and never feeds the turn. |
| B11 | Low | Test runtime is inflated by ~45-word mock replies and real-time playback waits. |
| B12 | Low | `requirements.txt` does not pin faster-whisper or sherpa-onnx. The CUDA base image tag in the Dockerfile was not checked against CTranslate2's cuDNN requirement. |
| B13 | Low | The Python 3.13 / sherpa-onnx 2.x combination has no espeak frontend for Piper voices (found during this audit). sherpa-onnx must be pinned below 2.0 for Piper. |

## 5. Missing requirements (versus the upgrade brief)
* Validated real ASR (faster-whisper and/or other local models), with GPU support checks and audio-format error handling.
* A real streaming LLM, native Ollama support, and cancellation verified against a real HTTP stream.
* Genuine visual understanding (VLM receives selected frames). When no VLM is available, an explicit "visual understanding unavailable" state.
* True end-to-end TTFAB measured from the last voiced sample, plus an endpointing study (false-termination rate).
* Interruption measured from speech onset on the client clock, ≥ 20 repetitions, with a streaming provider.
* Tests: HTTP adapters against mocked servers, timeouts, API failures, cancellation, VLM image transmission, ASR audio processing, browser interruption, concurrent users.
* Separate real and mock result files (`latency_real.*`, `interruption_real.*`, …), with model, hardware and network metadata.
* `TECHNICAL_REPORT.md`.

## 6. Performance bottlenecks (measured or derived)
1. **Endpoint wait (400 ms)** dominated end-to-end latency in every run (~600 ms from last voice, even with mocks).
2. **Serial ASR after endpointing.** For example, Moonshine-tiny takes 146–216 ms on this 2-core CPU, and nothing overlapped it.
3. **LLM time to first token.** Unknown for real models. It typically ranges from 150 to 400 ms for hosted APIs, and from 50 to 200 ms for a small local model on an RTX 4090.
4. **First-phrase TTS.** Piper (VITS) needs ~100–125 ms for 4–6 words on this CPU; espeak ~10 ms.
5. Client capture buffering (512-sample worklet chunks = 32 ms) and the 5 ms scheduling lead are minor.

## 7. Prioritized fixes (implemented in this upgrade, in order)

Outcome: see TECHNICAL_REPORT.md §12.5 for what was and was not demonstrated after these fixes.
1. **No silent mocks** (B1, B2): fallback-to-mock is off by default. Provider-used is labelled per turn. Heuristic VLM removed. "Visual understanding unavailable" state added.
2. **Real local providers**: sherpa-onnx Moonshine and Whisper ASR, streaming Zipformer ASR, Piper neural TTS (models from official GitHub releases), and a hardened faster-whisper adapter (GPU/CPU compute types). Native Ollama LLM and VLM added.
3. **Honest clocks** (B3, B4): capture-timestamped audio packets; e2e TTFAB from the last voiced sample to browser playback start; e2e interruption from speech onset to playback stop.
4. **Latency**: speculative turns at a short pause, with output gated until the endpoint is confirmed. An adaptive endpoint (per-speaker pause statistics plus transcript cues) replaces the fixed threshold, evaluated for false termination (B5, B6).
5. **Barge-in verified with real streaming** (B7): real HTTP SSE streams, real Piper TTS cancellation.
6. **Frame filter**: grid-local change detection and sharpest-frame selection, plus an "object appears" retention benchmark (B8).
7. **Tests** for every item in §5, and faster mock settings (B11).
8. **Docker/GPU**: pinned versions, cuDNN-compatible base image, a GPU diagnostics script (B12, B13).
