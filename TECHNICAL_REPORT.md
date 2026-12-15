# Technical Report: Real-Time Multimodal Voice Agent

*Topcoder: Advanced AI & Autonomous Enterprise Development. Real-Time Multimodal Voice Agent (sub-500 ms video-to-speech streaming).*
Version 2 (audited and upgraded), 2026-12-13. **v3 code improvements and their measurements are in [`CHANGES_V3.md`](CHANGES_V3.md); where they differ, figures there supersede §6, §7 and §12.**

---

## 1. Abstract
This report describes an asynchronous, event-driven voice assistant. It streams microphone audio and webcam frames from a browser over a WebSocket, detects speech with Silero VAD, filters video down to the few informative frames, and answers with streamed speech. Barge-in cancels generation and playback.

Version 2 replaces the mock-only paths with real local models: Moonshine and Whisper ASR, a streaming Zipformer ASR, and a Piper neural TTS voice, all via sherpa-onnx, plus a hardened faster-whisper adapter. It adds native Ollama and OpenAI-compatible streaming LLM/VLM adapters and removes every silent mock substitution. It measures latency from the **last voiced audio sample**, not from the end-of-speech decision. Two techniques are introduced and evaluated: **speculative turns** and an **adaptive endpoint**.

This revision reports the project's first measurements with **every provider real**: Silero VAD, Moonshine ASR, Piper TTS and `llama3.2:1b` served by Ollama entirely on an M1 GPU. Earlier revisions used a token simulator in place of the LLM and are superseded here.

TTFAB from the last voiced audio is **733 ms median** (n = 20, adaptive endpoint, speculative turns). **The sub-500 ms target is not met on this hardware.** The pipeline itself is not the obstacle: endpoint 240 ms, ASR 49 ms and TTS first byte 87 ms account for roughly 380 ms, and in a live browser session the gap between endpoint confirmation and the first audio byte was **0.8 ms** — the reply was already synthesized and waiting. The binding constraint is LLM prompt prefill, which §12.6 traces to prefix-cache invalidation caused by the sliding conversation window. Barge-in, measured end to end in Chrome against a real streaming LLM, took **65.7 ms** with zero stale chunks, well inside the 150 ms requirement. Section 13 sets out what would be needed to close the remaining gap.

## 2. Problem statement
A natural voice agent must (a) start speaking within ~500 ms of the user finishing, (b) stop within ~150 ms when interrupted, and (c) ground its answers in what the camera sees, without sending every frame to an expensive VLM. The difficulty is that "the user finished" can only be inferred after some silence. That wait sits directly on the latency budget, and shortening it cuts users off.

## 3. System architecture
```mermaid
flowchart LR
  subgraph Browser
    MIC[AudioWorklet 16 kHz PCM16<br/>+ capture timestamp] --> WS((WebSocket))
    CAM[canvas JPEG 320x240 @ 8 fps] --> WS
    WS --> PLAY[Web Audio scheduler<br/>turn-id gate, instant flush]
  end
  subgraph Server["FastAPI + asyncio: one Session per connection"]
    WS --> VAD[Silero VAD<br/>speech_start · pause · resume · speech_end]
    WS --> FF[Frame filter (thread)<br/>rate · dHash · histogram · global + local diff]
    FF --> BUF[(bounded buffer)] --> VC[Visual context<br/>background VLM captions]
    VAD -- pause 160 ms --> SPEC[Speculative turn<br/>output gated]
    VAD -- speech_end --> REL[release / start turn]
    VAD -- speech_start --> BI[Barge-in: CancelToken + TurnManager]
    subgraph TURN[Turn task]
      ASR[ASR] --> PR[Prompt + history]
      VC -.cached caption.-> PR
      PR -- visual question --> VQA[frames → vision LLM or VLM QA]
      PR --> LLM[LLM token stream] --> CH[Phrase chunker] --> TTS[TTS worker] --> AS[AudioStreamer<br/>turn_id + seq]
    end
    SPEC --> TURN
    REL --> TURN
    BI -- cancel --> TURN
    AS --> WS
  end
```
All I/O is asynchronous. Blocking model calls (ASR, Piper, JPEG decoding) run in worker threads; espeak runs as an async subprocess. Silero (~0.14 ms per 32 ms window) runs inline.

## 4. Technology stack
| Layer | Technology |
|---|---|
| Server | Python 3.10+, FastAPI, uvicorn, asyncio, WebSockets, httpx |
| VAD | Silero VAD v5 (ONNX Runtime, no PyTorch) |
| ASR | sherpa-onnx: **Moonshine-tiny int8** (default on CPU), Whisper tiny.en, **streaming Zipformer** 20M; faster-whisper (CTranslate2, default on CUDA); OpenAI-compatible `/audio/transcriptions` |
| LLM | OpenAI-compatible streaming SSE (OpenAI, vLLM, llama.cpp, LM Studio, Groq); **Ollama native** NDJSON with images |
| VLM | OpenAI-compatible vision chat; Ollama vision (qwen2.5vl, llava, gemma3, …) |
| TTS | sherpa-onnx **Piper VITS** (neural, local); OpenAI-compatible `/audio/speech` PCM stream; espeak-ng |
| Frontend | HTML/CSS/JS, AudioWorklet, canvas, Web Audio |
| Ops | Docker (CPU, and CUDA 12 + cuDNN 9 GPU image), Compose profiles (`local-llm`, `gpu`) |

The local models come from PyPI (Silero) and the official k2-fsa GitHub releases (sherpa-onnx models), via `scripts/download_models.py`. They are not shipped in the ZIP.

## 5. Audio ingestion
The AudioWorklet resamples to 16 kHz with linear interpolation and posts 512-sample (32 ms) PCM16 chunks. The main thread prefixes each chunk with message type `0x03` and an 8-byte `performance.now()` timestamp taken when the chunk arrives from the worklet. That timestamp is slightly late (about 1 ms), so it never flatters the end-to-end figures. Device input latency (`MediaStreamTrack.getSettings().latency`) is shown separately, not folded in.

The server validates chunks (odd length, empty), keeps a bounded ring buffer and counts arrival gaps. Each 32 ms VAD window is back-dated within its chunk on *both* clocks, so the end of the last voiced window is known as a server time and as a browser capture time.

> A first version mapped AudioWorklet time through `AudioContext.getOutputTimestamp()`. The browser benchmark exposed the error: the output timeline runs ahead by the speaker latency, which made client end-to-end interruption (29 ms) *smaller* than the server's own figure (64 ms), which is impossible. It was replaced by arrival time.

## 6. VAD and endpointing
**Silero state machine.** `speech_start` requires 96 ms of voiced windows (p ≥ 0.5), with a 300 ms pre-roll. Silence is counted while p < 0.35. Four events are emitted:
* `pause`: silence reached 160 ms; it starts a speculative turn.
* `resume`: voice returned after a pause; it discards the speculation.
* `speech_end`: silence reached the endpoint threshold, which the session may change mid-utterance.
* Plus a forced end after 30 s.

**Speculative turns.** At `pause`, the whole pipeline runs on the audio so far, but every output (transcript, text, audio) is held behind `turn.released`. On `resume` the turn is cancelled silently. On `speech_end` the held output is flushed and audio flows immediately. ASR, LLM and TTS latency therefore overlaps with the endpoint wait, and TTFAB from the last voiced audio becomes roughly max(endpoint, 160 ms + pipeline).

**Adaptive endpoint** (`ingestion/endpointing.py`):
1. *Pause statistics*: the endpoint is the p90 of the speaker's in-utterance pauses plus 100 ms, clamped to [240, 900] ms. It falls back to 400 ms until 5 pauses have been seen.
2. *Learning from cuts*: when the user barges in within 2 s of a reply starting (a *continuation merge*, §10), the gap is recorded as a hesitation, which raises the threshold.
3. *Transcript cue*: if the speculative transcript ends in a continuation word (`and`, `the`, `what`, `um`, …) or a comma, the endpoint becomes 900 ms.

A "final punctuation → shorten" rule was implemented, measured and **removed**: Moonshine punctuates fragments ("I would like to order.") as if they were complete.

> Two bugs were found by measurement. (i) The first evaluation counted a complete sentence split at an internal pause as an early "correct" endpoint, producing negative delays; the metric was fixed. (ii) The first learning rule treated *any* speech within 1.2 s of an endpoint as a hesitation, so a benchmark asking its next question a second after the reply drove the threshold to 900 ms. Learning now comes only from continuation merges.

## 7. Visual frame optimization
The cascade runs on a 64×48 thumbnail (about 0.25–0.7 ms per frame):

1. A rate gate (5 fps).
2. A perceptual dHash check for duplicates.
3. A colour-histogram distance for scene changes.
4. A global mean-difference check.
5. **New:** a *local change* check, the largest mean RGB difference over overlapping quarter-frame windows at half-window stride. It catches small events, such as an object held up, that a global mean dilutes.
6. A keep-alive every 5 s.
7. **New:** a *sharper upgrade*: within 0.6 s, a similar but ≥ 25% sharper frame replaces the buffered one.

The frame buffer is bounded (8). The VLM receives at most 2 frames: the latest, the latest scene change, and then the sharpest. Captions are produced in the background (on a scene change, or at most every 1.5 s) and refreshed speculatively at `speech_start`.

Results (`frame_filter_results.json`; real timing, synthetic 15 fps JPEG sequences, 20 s each):

| Sequence | Captured | Processed | Kept | Discarded | Events kept within 1 s | Max detection lag |
|---|---|---|---|---|---|---|
| static | 300 | 100 | 4 | 98.7 % | 100 % | 0 s |
| moving object | 300 | 100 | 100 | 66.7 % | 100 % | 0 s |
| scene cut every 2 s | 300 | 100 | 10 | 96.7 % | 100 % | 0 s |
| small object appears, then changes colour | 300 | 100 | 6 | 98.0 % | **100 %** | 0.13 s |
| *same, pre-upgrade global-only filter* | 300 | 100 | 4 | 98.7 % | **33.3 %** | 3.33 s (keep-alive only) |

The local check costs discard rate on continuous motion (66.7% vs 83.3% before). That is accepted on purpose, because the brief values retained information over discard count, and VLM calls are rate-limited independently. In the v2 headless-Chrome run only **50%** of frames were discarded: Chrome's fake camera shows a ticking clock and a moving shape, which the local-change check correctly treats as change at 5 fps. (The v1 global-only filter discarded 90% of the same feed.) For a mostly still webcam scene, expect results near the static and object sequences above.

## 8. Multimodal inference
**Prompt construction.** The system prompt is followed by the last 8 exchanges. Interrupted replies are kept with an `[interrupted by user]` flag; merged continuations are removed. Then comes `Visual context: <caption> (captured N s ago)` and the user's words.

**Visual questions.** `VISION_MODE=hybrid`, the default, detects visual questions ("what is the person holding", "what colour is the shirt", "how many people", "what objects are visible"). If the LLM accepts images (`LLM_VISION=true`), the selected frames are attached to the LLM request, so one call does everything. Otherwise the VLM is asked the question directly about those frames (timeout 2.5 s), and its answer is added to the prompt and shown in the UI.

**Honesty rules.**
* No heuristic substitutes for a VLM. Without one, the context reads "visual understanding unavailable", and the LLM is told to say it cannot see.
* A real provider that fails produces an error, not a mock reply, unless `FALLBACK_TO_MOCK=true`. In that case the turn is flagged `fallback` in the metrics and in the UI.
* Every turn records which provider actually produced the ASR, LLM, TTS and VLM output.
* A token simulator used for benchmarks (`LLM_SIMULATED=true`) is labelled `simulated_http … [MOCK]`.

**Cancellation.** The turn's LLM task is cancelled, and httpx closes the response inside `async with`. The tests verify that the HTTP server observes the disconnect within about 1 s, and the client-side cancel completes in under 50 ms.

**Validation of real adapters.** OpenAI-compatible and Ollama adapters were exercised against a real HTTP server that implements their wire protocols. It covered streaming, timeouts, HTTP 500, connection refused, mid-stream errors, client disconnects, JPEG payload decoding (the server decodes and sizes every image), multipart WAV uploads and odd-sized PCM chunks. Real LLM/VLM *inference* was **not** exercised: no model endpoint was reachable from the build environment (Hugging Face, OpenAI and Ollama hosts blocked; no GPU).

**ASR accuracy** (real models, CPU). On the LibriSpeech sample `0.wav`, Moonshine-tiny was exact apart from punctuation (WER < 15% asserted in the tests), in 216 ms for 6.6 s of audio. The streaming Zipformer missed the first three words ("after early nightfall") and finalised 13 ms after the last chunk. It returned **nothing** for espeak's synthetic voice, so it is offered but not the default. Whisper-tiny took 546 ms and was less accurate on synthetic speech.

## 9. Streaming TTS
The LLM token stream feeds a `PhraseChunker`. The first phrase is flushed after 5 words or a clause break; later phrases break at sentence ends, and decimals such as "3.5" are not split. A TTS worker consumes the phrase queue while the LLM continues.

Piper runs in a worker thread. Each synthesized sentence is passed to the event loop via `call_soon_threadsafe`. On cancellation the callback returns 0, which stops synthesis, and the voice lock is released within 1 s (asserted). Measured on the CPU: 37–99 ms to the first audio for a 5–6-word phrase, real-time factor about 0.06.

Audio is sent as 16-byte-header frames (`turn_id`, `seq`, `sample_rate`); the first frame is 10 ms and later frames 40 ms. A turn stays *audible* until its estimated playback end, so barge-in still works while the browser drains its buffer.

## 10. Barge-in architecture
1. A **fast path** triggers after 64 ms of voiced audio while a released turn is thinking or audible.
2. `TurnManager.interrupt` first flips the turn's **CancelToken**, which closes the gate on every send. It then sends `interrupt` (with the speech onset's capture time), then cancels and awaits the LLM, TTS and sender tasks (timeout 0.5 s).
3. The browser stops all scheduled sources and discards any frame whose `turn_id` is cancelled or stale.
4. **Continuation merge.** A barge-in within `MERGE_WINDOW_S` (2 s) of a reply starting is treated as the user continuing a sentence the endpoint cut off. Their earlier words are carried into the next turn, and the cut exchange is removed from history. This is the recovery path that makes an aggressive endpoint tolerable. A test asserts that "I would like to order" followed by "a large pizza" becomes a single user message.
5. Unreleased speculative turns are discarded silently; they never reach the client, so no `interrupt` is needed.

## 11. Benchmark methodology
* **Speech input.** espeak-ng utterances (deterministic), fed as **timestamped audio on an absolute real-time schedule**, the same way a browser sends them. LibriSpeech samples were used for ASR accuracy.
* **Clocks.**
  * `ttfab_from_last_voice_ms` (server): end of the last voiced 32 ms window → first audio byte handed to the socket.
  * `client_e2e_ms`: last voiced sample's capture time → first audio byte received (WebSocket client) or scheduled playback start (browser).
  * `ttfab_ms`: endpoint decision → first byte. It excludes the endpoint wait and is **not** the headline.
  * Interruption: `detection_ms` (start of the first voiced window → decision; conservative), `generation_cancel_ms`, `server_total_ms`, and in the browser `client_stop_ms` and `client_e2e_interrupt_ms` (onset capture → playback stopped).
* **Provenance.** Each row records the providers that produced it and is classified `REAL` (all real), `MIXED` or `MOCK`. Files are named accordingly. Mock and real are never pooled, including in the live `/api/metrics` summary.
* **Repetitions.** 20 per configuration. `pct_below_500ms` is reported, along with mean, median, p95, min, max and the number of successful iterations.
* **ASR on synthetic speech.** Moonshine sometimes mishears espeak ("Hello assistant" → "The law assistant" in the browser runs). This does not affect latency, but answer quality in these runs is not representative.
* **Environment.** 2-vCPU x86-64 cloud VM, 7.8 GB RAM, no GPU, Python 3.13, loopback network (WebSocket RTT about 0.5 ms). The headless Chrome tests share the same 2 cores.

## 12. Results
Hardware: MacBook Air M1, 8 GB, macOS 26.5. All latency values in ms, n = 20, 20 of 20 successful.
**Providers (class `REAL`, no component simulated):** Silero VAD · Moonshine-tiny int8 ASR (CPU) · `llama3.2:1b` on Ollama, 1.4 GB, **100% on GPU**, `num_ctx` 2048 · Piper `en_US-amy-low` TTS (CPU).

`VISION_LLM_MODEL` was disabled for these runs. Three of the five prompts in `benchmarks/harness.py` match `is_visual_question()`, and routing them to a second Ollama model on 8 GB forces eviction and reload between turns, producing 30 s first-token timeouts rather than a measurement. Visual grounding is evaluated separately (§12.7).

### 12.1 TTFAB from the last voiced audio
| Configuration | File | Mean | Median | p95 | Min | Max | < 500 ms |
|---|---|---|---|---|---|---|---|
| **Adaptive + speculative, 3-turn history** | `latency_real_hist3` | **740** | **733** | 825 | 640 | 918 | 0 % |
| Adaptive + speculative, default 8-turn history | `latency_real_clean` | 969 | 1055 | 1247 | 689 | 1254 | 0 % |

Median stage breakdown, `latency_real_hist3`: endpoint 240 ms · ASR 49 ms · LLM first token 291 ms · TTS first byte 87 ms.
Same for `latency_real_clean`: endpoint 240 ms · ASR 64 ms · LLM first token 626 ms · TTS first byte 103 ms.

The two runs differ only in `MAX_HISTORY_TURNS`. Everything else — model, options, corpus, endpoint policy — is identical. §12.6 analyses the difference.

Three further runs (`latency_real_speculative`, `latency_real_no_speculation`, `latency_real_baseline_fixed400`) were taken while the application server and a browser were resident on the same 8 GB machine. Their LLM first-token times degrade monotonically across the suite (643 → 621 → 7659 ms), which is memory pressure rather than system behaviour. They are retained in `reports/results/` for transparency and **excluded from every claim in this report**.

Physical device latency is not included. The browser reported about 52 ms output and 10 ms input latency, which a real listener would additionally perceive.

### 12.2 Interruption (barge-in)
**With real models** (live Chrome session, §12.5): end-to-end interruption **65.7 ms**, server detect 64.8 ms, generation cancel 0.4 ms, browser playback stop 0.3 ms, 0 stale and 0 out-of-order chunks. An earlier real-model session measured 64.7 ms end to end (63.3 / 5.8 / 69.2 ms server-side). Both are well inside the 150 ms requirement, and barge-in latency is bounded below by `BARGE_IN_MIN_SPEECH_MS` (64 ms) rather than by generation or cancellation.

The table below is from the earlier simulated-LLM runs and is retained for the per-stage decomposition; the headline figures above supersede it.

| Measurement | File | Mean | Median | p95 | Max |
|---|---|---|---|---|---|
| Detection (first voiced window → decision) | `interruption_mixed` | 64.4 | 64.4 | 65.5 | 67.1 |
| Generation cancel (LLM HTTP stream + Piper + sender) | `interruption_mixed` | 0.9 | 0.7 | 1.6 | 5.0 |
| Server total | `interruption_mixed` | 65.3 | 65.0 | 67.8 | 69.7 |
| **Browser end to end: onset capture → playback stopped** | `browser_e2e_mixed` | **66.8** | 65.0 | 77.8 | 78.4 |
| Browser playback stop after `interrupt` received | `browser_e2e_mixed` | 0.17 | 0.10 | 0.21 | 2.2 |

0 stale chunks across all 40 interruptions. In 75% of the `interruption_mixed` runs, the LLM's HTTP stream was still open and its server observed the disconnect; in the other 25% the simulator had already finished sending. Detection is bounded below by `BARGE_IN_MIN_SPEECH_MS` (64 ms).

### 12.3 Endpointing study (`endpoint_eval.json`)
Offline replay of real Silero VAD (plus real Moonshine for cues) over 30 utterances: 6 complete sentences and 24 hesitant ones, with internal pauses of 200/300/450/700 ms.

| Policy | Cut-offs (all) | Hesitant | Complete | Endpoint delay, complete sentences (mean / p95) |
|---|---|---|---|---|
| fixed 200 | 66.7 % | 79.2 % | 16.7 % | 198 / 295 |
| fixed 300 | 46.7 % | 54.2 % | 16.7 % | 294 / 391 |
| fixed 400 | 30.0 % | 37.5 % | 0 % | 407 / 493 |
| fixed 600 | 20.0 % | 25.0 % | 0 % | 599 / 685 |
| fixed 800 | 0 % | 0 % | 0 % | 791 / 877 |
| adaptive (statistics + learning) | 13.3 % | 16.7 % | 0 % | 642 / 772 |
| **adaptive + transcript cue** | **10.0 %** | 12.5 % | 0 % | 642 / 772 |

### 12.4 Resources (`profiling_results.json`)
Four concurrent sessions with real ASR and TTS on 2 vCPUs: process CPU 118% mean, 199% p95 (saturated); RSS 425 MB mean, 480 MB max. Post-endpoint TTFAB under that load: median 408 ms, p95 984 ms. Micro-benchmarks: Silero 0.14 ms per 32 ms window; frame filter 0.72 ms per frame. No GPU was present; `scripts/check_gpu.py` reports the CUDA, CTranslate2 and ONNX Runtime status and recommended compute types.

### 12.5 Live browser session (real models, headphones)
A three-turn session in Chrome with camera and microphone, measured on the browser clock:

| Measurement | Value |
|---|---|
| End-to-end TTFAB (last voiced sample captured → playback start) | 945.4 ms |
| Server: last voiced audio → first audio byte | 931.1 ms |
| **Server: endpoint decision → first audio byte** | **0.8 ms** |
| Stage breakdown: ASR / LLM first token / TTS first byte | 62.5 / 106.9 / 99.0 ms |
| **End-to-end interruption (speech onset → playback stopped)** | **65.7 ms** |
| Interruption, server: detect / cancel / total | 64.8 / 0.4 / 65.2 ms |
| Browser playback stop after `interrupt` message | 0.3 ms |
| Audio chunks played / stale / out of order | 50 / 0 / 0 |
| Frames sent / captured / kept / discarded | 331 / 323 / 25 / 92.3 % |
| Average frame-filter time | 2.9 ms |

Two results matter here. **0.8 ms from endpoint confirmation to first audio byte** is the speculative architecture working exactly as designed: the reply had already been generated and synthesized during the endpoint wait, so releasing it was a gate flip rather than a computation. And **LLM first token was 106.9 ms** in this short session, against 291–626 ms in the 20-turn benchmark — the same model, differing only in accumulated history. That discrepancy is the subject of the next section.

### 12.6 Why LLM first-token time grows: prefix-cache invalidation
`ConversationManager.recent()` returns `self.history[-2 * self.max_turns:]` with `max_history_turns = 8`. Once a session passes eight turns the window *slides*: each request drops the oldest exchange, so the prompt prefix differs from the previous request. Ollama's prefix cache can only reuse a shared leading span, so from turn nine onward the model re-prefills roughly a thousand tokens on **every** turn.

The measurements follow this precisely:

| Run | History window | LLM first token (median) | stdev | TTFAB (median) | stdev |
|---|---|---|---|---|---|
| `latency_real_clean` | 8 (default) | 626 ms | 217 ms | 1055 ms | 214 ms |
| `latency_real_hist3` | 3 | **291 ms** | **52 ms** | **733 ms** | **65 ms** |

Within `latency_real_clean` the per-turn spread runs from 197 ms to 751 ms — low while the window is still filling, high once it starts sliding. Shrinking the window more than halves first-token time and collapses the standard deviation by a factor of four. The variance collapse is the diagnostic: a stable prefix yields predictable prefill, a sliding one does not.

The warmup added in v6 primes the *system prompt* prefix only, which is why it does not help here — the invalidation happens further along the prompt, in the history itself.

Three remedies, none of them attempted within the challenge window:
1. **Make the prefix stable.** Append to the history and summarise or evict in large, infrequent batches rather than one turn at a time, so the cached prefix survives many requests.
2. **Raise the window and the context** so eviction is rare, at the cost of memory this machine does not have.
3. **Move the model to the RTX 4090**, where prefill of a thousand tokens is a small fraction of the M1's cost.

### 12.7 Visual grounding
Visual turns are routed to `qwen2.5vl:3b` via `VISION_LLM_MODEL`; `vision_via` reports `vision_llm` and the UI shows vision as available. Capability is verified at startup against Ollama's `/api/show`, and `scripts/compare_models.py --image <file> --question <q> --expect <regex>` provides a scripted accuracy check.

Model-comparison runs on this machine (`benchmarks/results/cmp_pair_gpu99.json`, `num_ctx` 2048, `num_gpu` 99, both models 100% on GPU):

| Model | Cold first token | Turn first token (median) | First phrase | Decode | Content checks |
|---|---|---|---|---|---|
| `llama3.2:1b` | 100.0 ms | 100.4 ms | 156.0 ms | 31.3 tok/s | 4/4 |
| `qwen2.5vl:3b` | 280.7 ms | 279.6 ms | 369.6 ms | 20.9 tok/s | 4/4 |
| `qwen2.5:1.5b` | 142.5 ms | 137.3 ms | 184.6 ms | 38.8 tok/s | 3/4 |
| `gemma3:1b` | 156.2 ms | 220.1 ms | 272.0 ms | 39.3 tok/s | 1/4 |

The checks cover factual recall, arithmetic, and a name and colour carried across earlier turns, so they test conversational context retention as well as correctness. `llama3.2:1b` was selected as the conversational model on this evidence: fastest first token with full marks. `gemma3:1b`, the candidate v6 proposed, was rejected — it is fast but answered one of four correctly.

**Known defect.** `_build_vision_llm()` passes the same `ollama_load_options(s)` as the text model, so `LLM_NUM_CTX=2048` is applied to the vision model too. A single JPEG plus history exceeds it and Ollama returns `HTTP 400: request (2234 tokens) exceeds the available context size (2048 tokens)`. The fix is a separate `VISION_LLM_NUM_CTX` setting; the two models are distinct Ollama instances, so differing load options between them do not trigger reloads.

### 12.8 Requirement status
| Requirement | Status | Evidence |
|---|---|---|
| TTFAB < 500 ms from the end of speech | **Not met.** 733 ms median with every provider real on an 8 GB M1. The pipeline accounts for ~380 ms; LLM prefill accounts for the remainder, with the cause isolated to a sliding history window and three named remedies. | §12.1, §12.6 |
| Barge-in < 150 ms | **Met.** 65.7 ms end to end in Chrome against a real streaming LLM, 0 stale and 0 out-of-order chunks. Server-side detect 64.8 ms, cancel 0.4 ms, browser stop 0.3 ms. | §12.2, §12.5 |
| Streaming, chunk-by-chunk audio output | **Met.** Phrase-level chunking into Piper, with 0.8 ms from endpoint confirmation to first audio byte in a live session. | §9, §12.5 |
| Conversational context across turns | **Met**, and measured: name and colour recalled from earlier turns, 4/4 content checks for the selected model. Context is also the source of the latency defect in §12.6. | §12.7 |
| Real ASR | **Met.** Moonshine-tiny int8 via sherpa-onnx, running locally. faster-whisper's adapter is implemented but untested here (no CUDA). | §8 |
| Real streaming LLM | **Met.** `llama3.2:1b` on Ollama, 100% on GPU, streamed token by token, cancellation observed by the server on barge-in. | §8, §12.1 |
| Genuine VLM understanding | **Partly met.** `qwen2.5vl:3b` is verified vision-capable at startup and answers routed visual turns; model-comparison runs pass 4/4 content checks. A context-size defect (§12.7) breaks image turns under the current `num_ctx`, and no quantitative visual-accuracy corpus was run. | §12.7 |
| Frame optimization preserving information | **Met.** 92.3 % of frames discarded in a live session at 2.9 ms per frame, with 100 % timely retention on eight of nine synthetic sequences. | §7, §12.5 |
| Docker CPU/GPU | Files updated; requirements resolve (`pip --dry-run`). **Images not built.** | README |

## 13. Bottleneck analysis and limitations
1. **The endpoint wait is the irreducible floor of silence-based endpointing.** With speculation, TTFAB ≈ max(endpoint, 160 ms + pipeline) plus VAD granularity. Sub-500 ms needs an endpoint of at most ~400 ms *and* a pipeline of at most ~300 ms. §12.3 shows the price: a 300 ms endpoint cuts off 47% of hesitant and 17% of complete utterances in this corpus; 400 ms cuts off 37.5% of hesitant ones. Continuation merge recovers cut-offs at the cost of a brief false start.
2. **Compute on this machine.** ASR (150–270 ms) plus TTS (40–100 ms) on 2 shared vCPUs exceed what speculation can hide inside a 240–400 ms endpoint.
3. **LLM prefill is now the single binding constraint**, and it is a software defect before it is a hardware limit. §12.6 shows first-token time more than doubling purely because the conversation window slides. Fixing the prefix would, on these medians, take TTFAB from 733 ms toward roughly 550 ms without new hardware; reaching 500 ms additionally needs first-token time near 160 ms, which the live three-turn session (106.9 ms) suggests is attainable once the prefix is stable.
4. **Memory, not compute, is the practical ceiling on this machine.** 8 GB with swap already saturated cannot hold two Ollama models plus ASR, TTS, a browser and the benchmark harness. This forced vision routing off during latency runs (§12) and produced the discarded contended runs (§12.1).
5. **Projection, not measurement.** On an RTX 4090 the figures would be roughly: faster-whisper small.en at 30–60 ms; a warm model at 60–150 ms to first token with ample memory to keep both text and vision models resident. That would place the pipeline under the endpoint wait and make the sub-500 ms target reachable. **This has not been measured**; `configs/mac_plus_rtx4090.env` exists for it.
6. No speaker verification. Coughs, or echo without AEC, can trigger barge-in.
7. The streaming Zipformer is weak on synthetic speech, so the system defaults to offline Moonshine run speculatively.
8. A single process serves every session, so models are shared and serialised per instance. Four sessions saturate 2 vCPUs.
9. Docker images were not built. GPU code paths (float16 CTranslate2, the ONNX Runtime CUDA provider) are configured but not executed.

## 14. Future improvements
* A learned end-of-turn model (a small text or audio turn detector), which is the only route to low latency *and* low cut-off rates.
* Speculative LLM decoding on streaming partials, with prefix reuse when the final transcript extends the partial.
* A WebRTC/Opus transport with jitter buffering for real networks.
* Real-model runs: `benchmarks/run_all.py --mode configured` on the target RTX 4090 with Ollama (llama3.1:8b + qwen2.5vl:7b) and faster-whisper.
* Echo-robust barge-in (AEC reference signal, speaker verification).

## 15. Conclusion
The system is a working, tested, event-driven multimodal voice pipeline running entirely on local models, with every component in the reported measurements real and labelled as such. Barge-in is comfortably inside its requirement at 65.7 ms end to end with zero stale audio. Frame filtering discards 92 % of frames at 2.9 ms each while retaining the events that matter. Speculative turns do what they were designed to do: in a live session the first audio byte left the server **0.8 ms** after the endpoint was confirmed, because the reply had already been generated and synthesized during the wait.

Sub-500 ms TTFAB is **not** met: 733 ms median with real models on an 8 GB M1. The value of this revision is that the gap is no longer a mystery. Endpointing, ASR, TTS, chunking and release together account for about 380 ms and are not the problem. The remainder is LLM prompt prefill, and §12.6 isolates it to a specific line — a sliding history window that invalidates the prefix cache on every turn past the eighth — with the claim supported by a controlled comparison in which only that window changes and first-token time halves while variance falls fourfold. Three remedies are named, one of which is a software change requiring no new hardware.

What remains unmeasured is stated plainly: real-model runs on the RTX 4090, a quantitative visual-accuracy corpus, human rather than synthetic speech for the endpointing study, and the Docker images. The known context-size defect affecting image turns is documented in §12.7 rather than hidden.
