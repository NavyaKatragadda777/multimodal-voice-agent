# Benchmark summary (2026-12-13 14:26)

> **MOCK MODE.** ASR and LLM (and TTS where noted) are offline mocks with *simulated* latency. These numbers validate the pipeline's orchestration overhead, streaming and cancellation logic. They are **not** real model performance and do not demonstrate the TTFAB target with real models.

All values: mean / median / p95 in ms.

## TTFAB

| Run | Providers | TTFAB (speech-end detected → first audio byte) | TTFAB from last voiced audio (incl. VAD hangover) | ASR | LLM first token | TTS first byte |
|---|---|---|---|---|---|---|
| default (MOCK) | asr=mock:placeholder [MOCK], llm=mock:template [MOCK], vlm=heuristic:pixel-stats [MOCK], tts=mock:tone-babble [MOCK] | 257.1 / 256.6 / 260.2 (n=20) | 658.8 / 656.1 / 685.1 (n=20) | 40.9 / 41.1 / 41.2 (n=20) | 120.9 / 120.9 / 121.6 (n=20) | 62.1 / 61.9 / 63.2 (n=20) |
| mock ASR/LLM + real espeak TTS (MOCK) | asr=mock:placeholder [MOCK], llm=mock:template [MOCK], vlm=heuristic:pixel-stats [MOCK], tts=espeak:espeak-ng/en-us [LOCAL] | 203.1 / 202.3 / 209.1 (n=20) | 603.5 / 600.6 / 632.3 (n=20) | 41.0 / 41.1 / 41.3 (n=20) | 121.0 / 121.0 / 121.4 (n=20) | 8.4 / 7.6 / 12.2 (n=20) |

VAD end-of-speech silence window: 400 ms (adds directly to perceived latency).

## Interruption (barge-in)

- Detection (first voiced chunk → decision): 34.4 / 34.2 / 36.1 (n=20)
- Generation cancel (decision → tasks cancelled): 0.3 / 0.3 / 0.4 (n=20)
- Server total: 34.7 / 34.5 / 36.3 (n=20)
- Stale chunks sent after interrupt: 0
- Iterations with server total < 150 ms: 100.0%
- Browser playback stop: measured in the web UI (see /api/metrics), not headless.

## Video frame filtering (real timing, synthetic sequences)

| Sequence | Captured | Processed | Kept | Discarded % | Scene retention % |
|---|---|---|---|---|---|
| static | 300 | 100 | 4 | 98.67 | 100.0 |
| moving | 300 | 100 | 50 | 83.33 | 100.0 |
| scene_cuts | 300 | 100 | 10 | 96.67 | 100.0 |

Overall discard: 92.89%

## Resources (4 concurrent sessions)

- Process CPU %: 10.9 / 10.0 / 31.9 (n=137) (cores: 2)
- RSS MB: 118.7 / 118.9 / 125.6 (n=137)
- GPU: GPU not available / not detected
- Micro-benchmarks: {"silero_ms_per_32ms_window": 0.1087, "frame_filter_ms_per_frame_320x240": 0.567}

## Real WebSocket run (loopback, real-time audio, MOCK)

`python -m benchmarks.latency_test --ws ws://127.0.0.1:8000/ws --iterations 10` against a running server
(mock ASR/LLM, real espeak-ng TTS, real Silero VAD).

- Client-observed: last voiced audio sample sent → first audio byte received: 621.0 / 612.5 / 660.8 (n=10)
- Client-observed: speech_end event received → first audio byte received: 202.8 / 202.1 / 206.1 (n=10)
- Server TTFAB: 201.4 / 200.6 / 205.2 (n=10)
- API/network time inside providers (remote_ms): 0.0 / 0.0 / 0.0 (n=10) (no remote providers in this run)
