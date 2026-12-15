# v3 code improvements: what changed, why, and the measured evidence

Scope: source code, algorithms, performance, correctness and tests. The architecture is unchanged.
Environment for every measurement: 2 vCPU, no GPU. "MIXED" = real Silero VAD, Moonshine ASR and Piper TTS, with an HTTP **LLM simulator** (120 ms to first token, 15 ms per token); no real LLM or VLM was reachable. Numbers are from `reports/results/*.json`.

Tests: **131 passed, 0 failed, 0 skipped** (`pytest -v`; v2 had 82).

## 1. Provider integration (`inference/http_utils.py`, all adapters)
| Change | Detail | Tests |
|---|---|---|
| Shared HTTP policy | Pooled keep-alive clients; separate connect, pool and per-read timeouts (the read timeout also bounds the wait for the first streamed token). | `test_provider_robustness.py` |
| Rate limits and transient errors | 429/500/502/503/504 and connection failures are retried **only before the first byte**, within a 1.5 s latency budget, honouring `Retry-After`. Errors carry `status` and `retry_after`. | 429-then-OK honours Retry-After; persistent 429 surfaces `status=429`; budget respected; Ollama 503 retried; TTS 429 retried |
| Malformed responses | Non-JSON or non-object SSE/NDJSON lines are counted. A stream with no content raises `empty or malformed stream`. A stream without `[DONE]`/`done` is flagged *truncated* (text kept, not hidden). VLM: missing fields, non-JSON body or empty answer raise `VLMError`. ASR: missing `text` raises `ASRError`. TTS: an HTTP 200 JSON/text body instead of PCM raises `TTSError`. A header read timeout is classified as a timeout. | malformed/truncated (OpenAI + Ollama), VLM malformed / non-JSON, ASR malformed, TTS error body |
| Health checks | `health()` on every adapter. HTTP adapters probe `/models` (Ollama: `/api/tags`, and the model must be pulled). Local engines run a tiny real inference. `GET /api/providers/health`, plus a background monitor every `HEALTH_INTERVAL_S` that also keeps HTTP connections warm. | `test_health_checks`, `test_providers_health_aggregate`, `test_health_endpoint` |
| Real vs mock separation | `RUN_MODE=real` refuses to start if ASR, LLM or TTS would be a mock (it raises with the reason). `RUN_MODE=mock` forces every stage to its mock. `auto` keeps v2 behaviour. The run mode is shown in `/api/health` and the UI `ready` message. Per-turn `providers` (plus `fallback` and `tts_cached` flags) are recorded. | `test_run_mode_real_refuses_mocks`, `test_run_mode_mock_forces_mocks` |

## 2. End-to-end latency (profiled first: `benchmarks/critical_path_profile.py`)
The per-stage trace, measured from the last voiced audio, showed: speculative turn at 172 ms, ASR 145 ms, LLM first token 124 ms (simulated), TTS 51 ms, first audio at 508 ms (median). Event-loop lag p95 was 1.2 ms, so there was no blocking work on the loop. The bottleneck is compute on the critical path, not the endpoint or I/O.

| Optimization | Evidence |
|---|---|
| **Incremental ASR** (`speech/incremental_asr.py`): transcripts of segments cut at *real* pauses are cached. That covers discarded speculative turns (their transcript was previously thrown away) and background decoding of long speech at short silences. At the pause only the tail is decoded. | Moonshine cost grows with length (1 s 75 ms … 8 s 353 ms). Critical-path decode on synthetic multi-phrase turns: **205 → 96 ms**, WER 0.223 → 0.184 (no loss). One human clip with a cut point: identical text, 152 → 105 ms. End to end on long turns: median **605 → 483 ms**. |
| Moonshine robustness fix found while testing: it returned "" when audio ended exactly at the last word, and also with pure digital-zero padding. Inputs now get 300 ms of −60 dBFS trailing noise. | `test_incremental_accuracy_and_speed_vs_full_decode` |
| Waiting for a running background decode (≤ 300 ms) instead of re-decoding in parallel. | Long-turn ASR p95 **414 → 165 ms** |
| **TTS opener cache** (LRU of phrases of ≤ 4 words, never caching fallback audio). | First-phrase TTS 51 → 12 ms. *The simulator always opens with "Sure.", so the hit rate here is 100%; with a real LLM the gain depends on how often openers repeat.* |
| **First-phrase time cap**: with a slow LLM, flush 3 or more words 150 ms after the first token. | `test_slow_llm_does_not_hold_first_audio` |
| **Conditional VQA**: targeted VLM questions are serial after ASR (they need the question), so they run only when the background caption is missing, old or outdated. | `test_vqa_policy_stale_skips_when_caption_fresh_and_asks_when_stale` |

TTFAB from the last voiced audio (MIXED, 20 iterations, short questions):

| | Mean | Median | p95 | < 500 ms |
|---|---|---|---|---|
| v2 default | 521 | 518 | 555 | 25 % |
| v3, opener cache disabled (realistic) | **517** | 503 | 588 | **45 %** |
| v3, opener cache hit on every turn (upper bound) | 486 | 470 | 602 | 75 % |

## 3. VAD and endpointing (`ingestion/vad.py`, `ingestion/endpointing.py`)
Measured first:
* **Stationary noise** (white or pink, down to 0 dB SNR): Silero alone gives no false starts and an unchanged endpoint. No change was needed, and none was made.
* **Speech-like background** (TV, other talkers 10–30 dB below the user): Silero keeps firing, turns start before the user speaks, and **the turn never ends** (67% of utterances missed).

Changes:
* **Near-field gate**, active only when the background is measured to be speech-like (Silero fired on ≥ 15% of ambient windows). Onsets must exceed the ambient speech level by 6 dB. In speech, background-level windows count as silence. Clean-room decisions are *identical* with the gate on or off (tested).
* **Foreground takeover**: resolves a TV that is already talking at session start (a sustained ≥ 12 dB level jump reclassifies the earlier audio as background).
* **Continuation cue fix**: Moonshine punctuates fragments ("Can you tell me what?"), which defeated the cue. The cue now ignores punctuation, and a single-word question counts as complete.

Endpointing study (`benchmarks/endpoint_eval.py`): 10 conditions (3 speaking speeds, short, long, hesitation, continuation, restart, pink noise, background speech). False termination and latency are reported separately.

| Policy | False termination (all conditions) | Endpoint latency mean / p95 |
|---|---|---|
| fixed 300 ms | 38.9 % | 338 / 399 ms |
| fixed 400 ms | 22.2 % | 448 / 516 ms |
| fixed 600 ms | 11.3 % | 630 / 690 ms |
| **adaptive + cue (v3 default)** | **2.8 %** | 627 / 994 ms |
| v2 adaptive (before the cue fix) | 19.2 % | 505 / 932 ms |

The latency cost is concentrated in ambiguous cases. Complete sentences (any speed) and short replies end in **400–440 ms**, the same as fixed 400 ms. Hesitations, continuations and restarts wait longer, which is exactly where waiting prevents cut-offs. Background speech: missed utterances **67% → 17%** (the remaining miss is the first question, which merges with the TV's startup false start).

## 4. Frame filtering (`vision/frame_filter.py`)
Weaknesses measured on new synthetic cases (v2 filter): a 24 px corner object caught only by the keep-alive (**3.3 s** late); lighting changes classified as *scene changes*; a camera pan keeping **66** frames; continuous motion keeping **every** sampled frame.

New cascade:
* byte-identical repeats skipped without decoding;
* adaptive sampling (2 fps when static, 5 fps when active);
* **photometric compensation** (per-channel gain/offset, applied only when lighting-like);
* **SSIM**;
* scene change = histogram change that lighting does not explain;
* **phase-correlation camera-motion model** (keep one frame per quarter-frame of new view, plus the settled view);
* local change over **1/8-frame** windows on the compensated residual;
* **keep-rate cap** (2/s, scene changes exempt);
* keep-alive and sharper-frame upgrade.

Reasons are grouped as semantic, maintenance or pixel-only.

| Sequence (20 s at 15 fps) | v2 kept / max lag | v3 kept / max lag |
|---|---|---|
| corner object (24 px) | 4 / **3.33 s** (keep-alive) | 5 / **0.27 s** |
| lighting change only | 6 (2 false "scene changes") | 4 (12 `lighting_change`, 0 semantic) |
| lighting + object together | 4 / 0 s | 4 / 0.13 s |
| camera pan | **66** / 0.13 s | **12** / 1.13 s |
| moving object | **100** | **27** (capped) |
| scene cuts | 10 / 0 s | 10 / 0.4 s |
| repeated frames | 2 | 2 (298 skipped without decode) |

Costs, stated plainly: adaptive sampling adds up to 0.4 s detection lag in static scenes. Within-1 s coverage of the pan fell from 100% to 85%, because v2 kept almost every frame. The filter takes about 1.4 ms per evaluated frame (v2 0.6 ms), in a worker thread at ≤ 5 fps.

## 5. Multimodal orchestration (`session.py`, `vision/visual_context.py`)
* **Turn-aligned frames**: frames are selected from the utterance window [speech onset − 1 s, endpoint + 0.3 s] on the server clock, not "latest". Each turn records `frames_used` with their times relative to the utterance start.
* **Stale caption detection**: a caption made from a frame older than the turn window is marked "may be outdated" in the prompt, and triggers targeted VQA under the `stale` policy.
* Verified by tests: ASR and visual-context retrieval overlap (elapsed < ASR + vision wait − 60 ms); the LLM request contains both the transcript and the visual context; a vision LLM receives only the in-window frame; a voice turn uses a frame that appeared mid-utterance.

## Unchanged and still not demonstrated
No real LLM or VLM run (Hugging Face, OpenAI and Ollama hosts blocked; no GPU), so no `*_real` result files exist. Barge-in did not regress: 66.7 ms mean, 77.9 ms max, 0 stale chunks over 20 runs. Docker images were not built (no daemon).
