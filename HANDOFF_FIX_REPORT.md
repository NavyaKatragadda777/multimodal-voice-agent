# Handoff fix report: timeouts, stuck "thinking", WebSocket drops

This covers the problems reported on the MacBook Air M1 (8 GB) with Ollama
`qwen2.5vl:3b` serving as both the LLM and the VLM. Each finding was reproduced
before it was fixed. Each fix has a regression test that fails on the previous
code (`v3_fix`) and passes now.

**What could and could not be measured.** The sandbox used for this work has
no Mac, no GPU, and no access to Ollama's model registry, so qwen2.5vl itself
was never run. Ollama's scheduling was reproduced with `tests/fake_ollama.py`:
one slot per model, queued requests get no bytes, and image prefill can't be
interrupted. Its timings are **simulated** and appear below only to show the
mechanism, never as performance results. The real numbers for your hardware
come from `scripts/ollama_probe.py` (section 6).

## 1. Request lifecycle (browser → models → browser)

```
browser  ── 0x03 audio (PCM16 + capture time) ─┐   ┌── 0x02 JPEG 320x240 @ 2-8 fps
         ── {"type":"text"} / ping / interrupt ─┤   │
app.py ws_endpoint: receive loop → inbox queue → worker → Session.handle_bytes / handle_text
session.on_audio → Silero VAD → speech_start (preempt caption) → pause → speculative turn → speech_end
session._start_turn → _run_turn:
   ASR (Moonshine, thread) ‖ visual.get_context (cached caption + turn-aligned frames)
   → image policy → LLM stream (_llm_stream: first-token deadline + status events)
   → PhraseChunker → _tts_worker (Piper, thread) → 0x10 audio chunks → browser playChunk
video: VideoIngestor → FrameFilter (thread) → VisualContextManager.on_decision → background caption
```

## 2. Root causes

### RC1: The LLM waits in Ollama's queue behind background captions (problems 1-4, 8)
* **Where:** `vision/visual_context.py`, `VisualContextManager.on_decision` / `refresh` / `_schedule`;
  `inference/providers.py`, `_build_vlm`; `session.py`, `_run_turn`.
* **Mechanism:**
  * With a live camera, a caption request (2 images, `FRAME_MAX_FOR_VLM=2`) was sent on every scene change, or every 1.5 s, plus once at every speech start.
  * The LLM and the VLM pointed at the same Ollama model. Ollama runs one request per model slot at a time, and a queued request receives **no bytes** until it is scheduled.
  * The user's turn therefore queued behind a caption whose image prefill was already running. httpx sees that silence as a read timeout (LLM 30 s, VLM 20 s), which explains `ReadTimeout`, the 22 s first token, and "thinking" with no progress.
  * Captions that time out count toward the error streak, which explains "vision: unavailable".
  * The TTS first byte (370 ms) and the empty ASR column ("-", because typed turns skip ASR) were normal. **The time was spent queued.**
* **Reproduction (fake Ollama, 5 s per image, 1 s prompt prefill; simulated):**

  | | text-only turns: LLM queue wait | visual turn: queue wait |
  |---|---|---|
  | before (v3_fix) | 3.2 s, 8.8 s, 8.9 s | 18.7 s |
  | after, your config (vision LLM, shared) | 0.0 s, 0.0 s, 0.0 s | 0.0 s (1 image sent instead of 2) |
  | after, text-only LLM + VLM on the same server | 3.4 s*, 0.0 s, 0.0 s | 0.0 s |

  \* A caption that started before anyone spoke. No scheduling policy can predict the first utterance.
* **A larger timeout alone would not fix this.** Cancelling a caption doesn't free the server while its image prefill is still running. A first attempt (cancel captions at turn start, cap their duty cycle) left the waits at about 10 s. That was measured, and the fix was changed as a result.

### RC2: A stalled receive loop gets the WebSocket closed with code 1011 (problem 5)
* **Where:** `app.py`, `ws_endpoint`. It awaited `session.handle_bytes(...)` inline, inside the receive loop.
* **Mechanism:**
  * While a message was being processed, or while the event loop was blocked, nothing read the socket.
  * The websockets library stopped handling keepalive pongs, and uvicorn closed the connection with **1011 "keepalive ping timeout"**. Nothing was logged: the handler never raised.
  * Reproduced with real uvicorn 0.54 and websockets 17.4: a 40 s processing stall closed the connection at 40.0 s with 1011.
  * The browser threw the close code away and printed only "connection lost, reconnecting...".
* **What remains unproven on your Mac:** what stalls the loop there. Likely candidates are memory pressure (a ~3.2 GB model, ASR, TTS and Chrome on 8 GB, which leads to swapping) and CPU starvation. The server now logs every event-loop stall over 250 ms and the close code of every disconnect, so the next drop will name its cause.

### RC3: After a reconnect the client drops all new audio (problem 5, follow-on)
* **Where:** `frontend/app.js`, `playChunk` / `onEvent("ready")`.
* **Mechanism:**
  * Turn ids restart at 1 in a new server session, but the client kept `playTurn`, `cancelled` and `expectedSeq` from the old session.
  * `turn < state.playTurn` therefore marked every new chunk as stale. The assistant answered in text but never spoke.
  * Reproduced in headless Chrome: on the old frontend no audio played after a reconnect.

### RC4: No first-token deadline, so "thinking" stays up for 30 s (problems 1-2)
* **Where:** `session.py`, `_run_turn`.
* **Mechanism:** the only bound was httpx's read timeout (30 s) on a request that is silent while queued or while the model loads. The client got nothing during that time, then a bare `ReadTimeout`.

### RC5: Wrong interpreter, or a silent mock fallback (problems 6-7)
* **Where:** `config.py`, `inference/providers.py`.
* **Mechanism:**
  * `No module named 'sherpa_onnx'` means the server ran under an interpreter without the venv's packages.
  * With `RUN_MODE=auto` and `ALLOW_MOCK=true`, a missing real ASR or TTS becomes a labelled MOCK, which produces `[mock transcript ...]`.
  * Separately, `.env` is loaded with `override=False`, so **a variable exported in your shell silently beats `.env`**. That can explain "I changed `.env` and nothing changed".
* **Fix:**
  * The server logs its interpreter and venv status at startup.
  * `python app.py` refuses Python < 3.10.
  * `scripts/doctor.py` shows, for every key setting, whether it came from the shell, `.env` or the default.
  * The recommended profiles use `RUN_MODE=real` and `ALLOW_MOCK=false`, so a missing model stops startup with an error instead of becoming a mock.

## 3. Fixes, in priority order (all implemented)

| # | Fix | Files |
|---|---|---|
| P1 | Inbound messages are queued by the receive loop and processed by a worker, so the socket is always read. Backlog metric and warning; close code and reason logged and counted (`/api/health` → `disconnects`); event-loop lag monitor (`/api/health` → `event_loop`); ping interval and timeout configurable (`WS_PING_*`) | `app.py`, `diagnostics.py`, `config.py` |
| P1 | First-token deadline (`LLM_FIRST_TOKEN_TIMEOUT_S`, default 30 s): a `status` event every 2 s (UI shows "waiting for model 6s / 30s"), then a clear error with `recoverable: true`. The abandoned request is closed so the server drops it, and the next turn works | `session.py` (`_llm_stream`), `inference/providers.py`, `frontend/app.js` |
| P1 | Per-session client state reset on `ready`; close code shown in the log; reconnect backoff 1→10 s; stale sockets ignored | `frontend/app.js` |
| P2 | Shared-server detection: an Ollama LLM and VLM on the same host:port; override with `VLM_SHARED_WITH_LLM` | `inference/providers.py` |
| P2 | `VLM_CAPTION_MODE=auto` → **off** when the server is shared and the LLM can see: the LLM looks at the latest frame itself, only for visual questions | `session.py`, `vision/visual_context.py` |
| P2 | On a shared server with background captions (text-only LLM): no caption while the user speaks or a turn is active; the in-flight caption is cancelled at speech or turn start; captions start only after a quiet period of 2× the caption duration; duty cap `VLM_MAX_DUTY`; no speculative caption | `vision/visual_context.py` |
| P2 | Image policy `LLM_IMAGE_POLICY=auto`: on a shared server, frames go to the LLM only when no fresh caption exists, and only 1 frame. Serial targeted VQA is off on a shared server (it would queue in front of the LLM) | `session.py` |
| P2 | Caption errors: retry normally, then exponential backoff (2 s … 60 s) once unavailable; any success restores "vision: available" | `vision/visual_context.py` |
| P2 | `VLM_TIMEOUT_S` setting; the LLM HTTP timeout is now always above the first-token deadline | `config.py`, `inference/providers.py` |
| P4 | `scripts/doctor.py`, `scripts/ollama_probe.py`, `configs/mac_m1_8gb.env`, `configs/mac_plus_rtx4090.env` | new |

Unchanged: ASR, VAD/endpointing, frame filter, TTS, barge-in and the disconnect cleanup. The `tests/fake_servers.py` f-string fix is preserved.

## 4. Tests

The full suite, run with Python 3.13 in this sandbox (Playwright with Chrome and espeak-ng available): **156 passed, 0 failed, 0 skipped**.
That is the previous 141 plus 15 new. On your Mac the browser and espeak-dependent tests may skip, as in your 135 passed / 6 skipped baseline.

| New test | Proves | On v3_fix |
|---|---|---|
| `test_ws_transport.py::test_slow_message_processing_does_not_drop_the_websocket` | 3 s processing stall with a 1 s keepalive: the connection survives | **fails with 1011** |
| `test_ws_transport.py::test_close_code_is_recorded` | the close code is recorded | fails |
| `test_browser.py::test_audio_plays_after_websocket_reconnect` | real Chrome: audio plays after a drop and reconnect; 0 stale chunks; close code shown | **fails (no audio)** |
| `test_ollama_coordination.py::test_vision_llm_on_shared_server_never_queues_text_turns_behind_captions` | queue wait < 0.2 s, no captions, 1 image for a visual question | new API |
| `…::test_text_only_llm_captions_yield_to_the_conversation` | captions deferred; turns 2..n do not queue | new API |
| `…::test_turn_start_preempts_inflight_caption` | turn start cancels the in-flight caption | new API |
| `…::test_first_token_deadline_gives_status_events_and_recoverable_error` | status events, an error after 1 s (not 35 s), request closed, the next turn works | new API |
| `…::test_caption_errors_back_off_then_recover` | backoff, then recovery to available | new API |
| `…::test_shared_mode_defers_captions_while_busy_and_after_activity` | busy gate, quiet period, no speculative caption | new API |
| `…::test_shared_server_detection` | localhost == 127.0.0.1, other port/host, overrides | new API |
| `test_ollama_probe.py` | the probe runs and interprets serialisation and uncancellable prefill correctly | new |
| `test_diagnostics.py` (4) | loop-stall detection, Python guard, close-code text, doctor's shell-vs-.env provenance | new |

End-to-end check in headless Chrome with **real** Moonshine ASR, Silero VAD and Piper TTS, your `.env` shape, and the fake Ollama:
* Speech was transcribed and the replies were spoken: 413 chunks, 0 stale.
* 0 captions were sent, visual questions carried 1 image, and every Ollama queue wait was 0.0 s.
* The only close was 1001, when the page closed.

## 5. Run the updated app (Mac)

```bash
cd ~/Downloads/multimodal_voice_agent
source .venv/bin/activate                     # Python 3.11.18, no Conda
pip install -r requirements.txt               # nothing new is required
lsof -nP -iTCP:8000 -sTCP:LISTEN              # must print nothing: one server instance only
python scripts/doctor.py                      # fix every FAIL; read the "shell OVERRIDES .env" warnings
python -m pytest -q                           # expect 0 failed
python scripts/ollama_probe.py --model qwen2.5vl:3b   # ~2-3 min, saves benchmarks/results/ollama_probe_*.json
python app.py                                 # uses WS_PING_* settings; open http://localhost:8000
```
Your current `.env` needs no changes to get the fixes: auto-detection turns captions off for it. Recommended additions are in `configs/mac_m1_8gb.env`, especially `RUN_MODE=real`, `ALLOW_MOCK=false` and `FRAME_MAX_FOR_VLM=1`.
If you run with the uvicorn CLI instead, add `--ws-ping-interval 20 --ws-ping-timeout 30`.

## 6. Verification procedure

Keep the server terminal visible. `curl -s localhost:8000/api/health | python -m json.tool` shows `event_loop`, `disconnects` and `vlm_shared_with_llm`.

1. **Text:**
   * Type "Tell me a fun fact".
   * Expect a reply, with the pill going "thinking" → (possibly "waiting for model Ns / 30s") → "assistant idle".
   * The metrics should show `images to LLM: false`, and the server log should have no `VLM caption` lines.
2. **Audio:**
   * Say "What is two plus two?". The transcript must be your words, not `[mock transcript …]`.
   * The providers table must show `sherpa_moonshine` and `sherpa_piper` (not MOCK).
3. **Vision:**
   * Hold up an object and ask "What am I holding?". Expect `images to LLM: true`, a sensible answer, and the vision pill "vision: available".
   * Check `/api/health` → `providers.vlm_shared_with_llm: true`.
4. **TTS:** the reply is audible. The "chunks played / stale / out-of-order" counters show stale = 0.
5. **Interruption:** while it is speaking, say "stop, wait". Playback must stop and the log must show `interrupted turn N`.
6. **Robustness:**
   * Run `ollama stop qwen2.5vl:3b`, then ask a question. Expect either an answer after the reload (status events meanwhile) or "did not start answering within 30 s … (you can try again)". The next question must work.
   * Reload the page mid-reply: the server logs `websocket closed: code=1001`, and the next session speaks normally.
   * If "connection lost" appears, note the code in the browser log. With 1011, look for `event loop was blocked for … ms` and `inbound WebSocket backlog` in the server log and check swap (`sysctl vm.swapusage`).

## 7. Hardware strategy

* **What the M1 8 GB can and can't do:**
  * qwen2.5vl:3b (Q4_K_M, about 3.2 GB) plus Moonshine, Piper, Silero and Chrome fit, but with little headroom.
  * Every image costs a vision-encoder pass on top of the text prefill.
  * Your own measurement already puts the TTS first byte at **370 ms**. That leaves about 130 ms of a 500 ms budget for endpointing, ASR and the LLM's first phrase.
  * **Sub-500 ms TTFAB is not realistic on this Mac with a 3B vision model, and nothing here claims it.** What the fixes do provide: every turn gets an answer or a clear error, text turns never wait behind vision work, and vision costs time only for visual questions.
* **Mac only, practical:**
  * Option A (your models, `configs/mac_m1_8gb.env`): one vision LLM with captions off.
  * Option B: a 1-1.5B text model (gemma3:1b / qwen2.5:1.5b) for conversation, plus qwen2.5vl:3b captioning in the background at a capped duty cycle.
  * Decide with the probe numbers: if `text_ttft_s` for qwen2.5vl:3b is well above 1 s, B will feel much faster for ordinary turns.
* **Recommended for the evaluation (`configs/mac_plus_rtx4090.env`):**
  * The Mac keeps the browser, VAD, ASR and TTS, so there is no network on the audio path.
  * The **4090 runs both models** through Ollama: a 7B text LLM for turns and qwen2.5vl:7b for captions, with `OLLAMA_NUM_PARALLEL=2`. That way captions never compete with the conversation, and the Mac's 8 GB is no longer under memory pressure.
  * Network cost: run `ollama_probe.py --url http://<gpu>:11434 …` from the Mac. The LAN or SSH-tunnel round trip is included in its `text_ttft_s`.
  * VLM only on the 4090 (LLM on the Mac) is the weaker split: the Mac would still run a 3B model on the critical path.
* **Still to measure on the real hardware before claiming any latency:**
  * The probe JSON from both machines.
  * Then the browser end-to-end numbers (`/api/metrics`, `real` section, client_e2e_ms) with real ASR, LLM, TTS and playback.
