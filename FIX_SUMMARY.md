# Fix summary: sessions leaking from the registry after a WebSocket disconnect

Failing test: `tests/test_integration.py::test_disconnect_mid_turn_is_clean`.
After the client disconnected mid-turn, `/api/health` still reported `sessions == 1` (expected 0).

## 1. The bug and its root cause

**Symptom.** A client connects to `/ws`, receives `ready`, sends a text request, receives `turn_start` and disconnects. The session stays in the server's registry (`state["sessions"]`) indefinitely.

**Root cause: the order of operations in the handler's cleanup block, combined with how the handler is cancelled.**

The old `finally` block in `app.py` was:

```python
finally:
    await session.close()                  # 1. cancel the turn, stop video, ...
    state["sessions"].discard(session)     # 2. unregister
```

When a client disconnects, the handler is often *cancelled*, not just handed a disconnect message:

* Starlette's `TestClient` WebSocket session, on exit, queues `websocket.disconnect` and **immediately cancels the app's cancel scope** (its exit callbacks run in reverse order: `close()` → `cs.cancel()` → `fut.result()`).
* A real server cancels handlers the same way at shutdown.

The cancellation can land before the handler has read the disconnect message, or while it is inside `finally`. Under anyio, the cancellation is re-delivered at every `await` in that block. So `await session.close()` raised `CancelledError` at its first real suspension point: waiting for the turn's tasks to cancel. Line 2 never ran, and the session stayed registered forever.

Whether it fails depends on a race: does the handler process the disconnect before the cancel arrives? That is why the test passed on some machines and failed on others. Driving the ASGI app with exactly those semantics reproduces it deterministically: cancelling the handler 0 ms after the disconnect left 1 session registered, while a 1 ms or longer gap left 0.

**Related defects in the same path (also fixed):**

* `Session.close()` cancelled only the *current* turn (`TurnManager.shutdown()` → `interrupt()`). Tasks of earlier turns that were still unwinding, the background incremental-ASR job, and fire-and-forget partial-transcript sends (`asyncio.ensure_future`) were never cancelled or awaited.
* Cleanup was a single chain of awaits. Any step that raised skipped all later steps, including unregistering.
* A closed session still accepted input, so a message arriving during teardown could start a new turn.

**Python version compatibility (separate earlier fix, preserved).** `tests/fake_servers.py` contained an f-string that reused its own quote character inside a replacement field, `{body["messages"][-1]["content"][-60:]}`. That is valid only on Python 3.12+ (PEP 701). On Python 3.10/3.11 it is a `SyntaxError`, which prevents every test module importing `fake_servers` from loading. It now uses single quotes inside the braces, so the whole project compiles on Python 3.10, 3.11, 3.12 and 3.13.

## 2. What changed in each file

| File | Change |
|---|---|
| `app.py` | **WebSocket handler `finally`:** (1) `session.begin_close()` and `state["sessions"].discard(session)` run first and synchronously, so cancellation cannot interrupt them. (2) Cleanup runs as a separate task, `asyncio.ensure_future(session.close())`, registered in a new `state["cleanups"]` set that removes it automatically when done. (3) The handler awaits it through `asyncio.shield(...)`, so a cancelled handler cannot abort the cleanup. The "client disconnected" log line moved to a done-callback. **Lifespan shutdown:** sessions still open are gated and closed, and *all* pending cleanup tasks are awaited (`gather(..., return_exceptions=True)`), so nothing outlives the app. |
| `session.py` | **New `begin_close()`** (synchronous): sets `closed = True`, which stops all sends, and cancels every turn's token. **`close()` rewritten:** idempotent and safe to call concurrently (all callers await one shared, shielded `_close_task`), and never raises. **New `_do_close()`:** runs the cleanup steps in order, each isolated by `try/except` with logging: background ASR job → all turn tasks → session-owned tasks → video ingestion → visual context. **New `_spawn()`** registers fire-and-forget work (partial-transcript sends) in `_bg_tasks`; **new `_cancel_bg_tasks()`** and **`_cancel_inc_asr()`** cancel and await it. **`handle_bytes()` / `handle_text()`** ignore input once the session is closed, so no new turn can start. |
| `interruption/barge_in.py` | `TurnManager` now tracks every turn that still owns running tasks (`_turns`, pruned when a new turn is created). **New `cancel_tokens(reason)`** gates every tracked turn synchronously. **New `cancel_all(reason)`** cancels and awaits the tasks of *all* tracked turns, bounded by `cancel_timeout_s`, and returns how many were still running. **`shutdown()`** now calls `cancel_all()` instead of interrupting only the current turn. Barge-in (`interrupt()`) is unchanged. |
| `tests/fake_servers.py` | Python 3.10/3.11 syntax fix at line 143 (single quotes inside the f-string replacement field). Behaviour unchanged. |
| `tests/test_disconnect.py` | **New:** 10 regression tests (section 4). |
| `FIX_SUMMARY.md` | **New:** this document. |

No algorithm, benchmark result, configuration default or other documentation was changed. The originally failing test is unchanged.

## 3. How the new cleanup mechanism works

```
client disconnects / handler cancelled
        │
        ▼
finally:  session.begin_close()          ← synchronous, cannot be interrupted
            ├─ closed = True             → send_json / _send_audio become no-ops
            └─ cancel_tokens()           → every turn's CancelToken is set;
                                           AudioStreamer checks the token before
                                           each frame, so no stale audio can leave
          state["sessions"].discard(s)   ← synchronous; removes exactly this object
          cleanup = ensure_future(s.close())  ← independent task, tracked in
                                                state["cleanups"]
          await shield(cleanup)          ← if the handler is cancelled, cleanup
                                           keeps running to completion
        │
        ▼
Session._do_close()  (each step isolated; one failure does not stop the rest)
  1. background incremental-ASR job: cancelled and awaited
  2. TurnManager.cancel_all(): tasks of *every* live turn cancelled and awaited
     (ASR, visual context, LLM stream (closes the HTTP connection), TTS worker,
     speculative turns)
  3. session-owned fire-and-forget tasks: cancelled and awaited
  4. video ingestion worker stopped
  5. in-flight VLM caption cancelled
        │
        ▼
app shutdown (lifespan exit): close any remaining sessions, await all cleanups
```

Properties:

* **Unregistration cannot be skipped.** It happens before the first `await` in `finally`.
* **Idempotent.** `close()` can be called any number of times, even concurrently (handler, lifespan, tests). Everyone awaits the same cleanup.
* **Cannot remove another session.** The registry is a set of session objects, and each handler discards only its own object (`set.discard` is a no-op if it is already gone).
* **No stale audio, and no resuming turn.** Tokens are cancelled synchronously before anything else, and frame emission checks the token. After close, input is ignored, so no new turn can start.
* **Connected clients are unaffected.** All state touched is per-session. Barge-in, speculation and playback tracking behave exactly as before for sessions that stay connected.
* **No arbitrary sleeps.** The tests wait on the app's own cleanup tasks.

## 4. The 10 new tests (`tests/test_disconnect.py`)

The tests drive the ASGI app directly through a small client that reproduces the Starlette `TestClient` exit sequence exactly: queue `websocket.disconnect`, then cancel the handler task, with a configurable gap. They then **await the app's cleanup tasks** (`drain_cleanups`, no sleeps) and inspect the `Session` object the app created (captured by a `monkeypatch`ed subclass). `assert_fully_stopped()` checks that the session is closed, every task of every turn and every session-owned task has finished, every turn's token is cancelled (or the turn completed), and the video worker has stopped.

| # | Test | What it verifies |
|---|---|---|
| 1 | `test_registry_empty_whenever_handler_is_cancelled[0.0]` | The exact failing scenario, with the handler cancelled immediately after the disconnect (the race that leaked). Registry is empty right after the handler ends; all work is stopped after cleanup. |
| 2 | `…[0.001]` | Same, with the cancel arriving 1 ms later (the handler is likely mid-cleanup). |
| 3 | `…[0.05]` | Same, with the cancel arriving 50 ms later (the handler has probably finished). |
| 4 | `…[None]` | Clean disconnect with no cancellation at all (a normal close). |
| 5 | `test_disconnect_during_llm_generation_stops_generation_and_audio` | Disconnect while a slow LLM is streaming tokens: the LLM task is cancelled, the turn's token is set, no `assistant_delta` and no audio frame is sent after the disconnect, and the session is fully stopped. |
| 6 | `test_disconnect_during_tts_streaming_leaves_no_stale_audio` | Disconnect while TTS is streaming in real time: no audio frame after the disconnect, the turn's `chunks_sent` stops increasing, `chunks_after_cancel == 0`, and the old turn cannot resume (token cancelled, tasks finished). |
| 7 | `test_disconnect_with_concurrent_turns_cancels_all_of_them` | Two live turns at once: turn 1 owns a task that is slow to honour cancellation, so it is still running when turn 2 interrupts it. The disconnect must stop **both** turns (the old code stopped only the current one), with no audio afterwards. |
| 8 | `test_other_clients_unaffected_by_a_disconnect` | Two clients. One disconnects mid-turn: only its session is removed from the registry, and the other client's turn completes normally (audio, `turn_end`, `pong`). The second client then disconnects cleanly and is also cleaned up. |
| 9 | `test_close_is_idempotent_and_rejects_new_input` | `close()` called concurrently twice and then again is safe and leaves everything stopped. After close, text and audio input are ignored (no new turn id is allocated). |
| 10 | `test_server_shutdown_closes_open_sessions` | Server shutdown (lifespan exit) with a session still connected mid-turn: the session is closed and fully stopped, and the registry is empty. |

All 10 fail on the code before the fix and pass after it.

## 5. How to run the tests

```bash
cd multimodal_voice_agent
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
python scripts/download_models.py --all               # optional: enables tests that use real local models
# optional, for skipped extras: sudo apt install espeak-ng ; pip install playwright (+ Chrome/Chromium)

pytest tests/test_disconnect.py -v                                    # the 10 new tests
pytest "tests/test_integration.py::test_disconnect_mid_turn_is_clean" -v   # the originally failing test
pytest -v                                                             # full suite
```

To repeat the originally failing test many times:

```bash
for i in $(seq 1 50); do pytest -q "tests/test_integration.py::test_disconnect_mid_turn_is_clean" | tail -1; done | sort | uniq -c
```

Tests that need espeak-ng, the downloaded models or Playwright + Chrome skip automatically when those are missing. The new disconnect tests need none of them.

## Verification performed

| Check | Result |
|---|---|
| `test_disconnect_mid_turn_is_clean`, 50 consecutive runs | 50 passed |
| `tests/test_disconnect.py` + `tests/test_integration.py`, 10 consecutive runs | 20 of 20 passed each time |
| Full suite, Python 3.13 (Starlette 1.7.0) | **141 passed, 0 failed, 0 skipped** |
| Full suite, Python 3.11, fresh virtual environment (Starlette 1.10.0) | **141 passed, 0 failed, 0 skipped** |
| Every `.py` file compiles on Python 3.10 / 3.11 / 3.12 / 3.13 | 0 syntax errors on each |
| Real uvicorn server, 5 clients disconnecting concurrently while audio streams | registry empty within 38 ms; no errors in the server log |
