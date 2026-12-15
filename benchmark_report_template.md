# Benchmark Report: Real-Time Multimodal Voice Agent

> Fill in every `TODO`. Tag every number with how it was measured (server clock, client clock or browser) and with the provider configuration. **Any result from a run containing a mock component must be labelled MOCK and must not be presented as model performance.**

## 1. Summary
- Date / commit: TODO
- Hardware: TODO (CPU model and cores, RAM, GPU model and VRAM, driver / CUDA version)
- Network: TODO (loopback / LAN / WAN; measured RTT to API endpoints)
- Headline: TTFAB p50 / p95 = TODO ms (REAL / MOCK); barge-in server total p95 = TODO ms; browser playback stop p95 = TODO ms

| Target | Result | Met? | Evidence (file) |
|---|---|---|---|
| TTFAB < 500 ms | TODO | TODO | `reports/results/latency_*.json` |
| Barge-in < 150 ms | TODO | TODO | `reports/results/interruption_*.json` |

## 2. Implementation
### 2.1 Pipeline
Describe the configuration used (see README → Architecture): ingestion, VAD, frame filtering, background captioning, ASR ‖ vision, LLM → phrase chunker → TTS worker, turn-tagged streaming.

### 2.2 Provider configuration
| Stage | Provider / model | Local or API | Device | Mock? |
|---|---|---|---|---|
| VAD | TODO | | | |
| ASR | TODO | | | |
| LLM | TODO | | | |
| VLM | TODO | | | |
| TTS | TODO | | | |

Relevant `.env` values: `VAD_MIN_SILENCE_MS`, `BARGE_IN_MIN_SPEECH_MS`, `TTS_FIRST_PHRASE_WORDS`, `TTS_CHUNK_MS`, `VIDEO_SAMPLE_FPS`, `FRAME_*`, `VISION_MODE`: TODO

## 3. Experimental methodology
- Input speech: espeak-ng utterances (`benchmarks/fixtures.py`) fed in **real time** through Silero VAD, and/or recorded human speech: TODO
- Iterations per experiment: TODO (≥ 20 recommended); warm-up iterations excluded: TODO
- Commands:
  ```
  python -m benchmarks.run_all --mode configured --iterations 20
  python -m benchmarks.latency_test --ws ws://HOST:8000/ws --iterations 20
  ```
- Browser measurements: N sessions in TODO browser, values taken from `/api/metrics` (`client_ttfab_ms`, `client_stop_ms`).
- Definitions: see README → "What is measured, and where".
- Threats to validity: synthetic speech vs. natural speech; loopback vs. real network; API latency variance by time of day; thermal throttling.

## 4. Results
### 4.1 Time to first audio byte
| Metric | mean | median | p95 | n | Clock |
|---|---|---|---|---|---|
| TTFAB (speech end → first byte) | | | | | server |
| TTFAB from last voiced audio | | | | | server |
| Client e2e from last voiced audio | | | | | client |
| Browser speech-end → playback | | | | | browser |

Breakdown (critical path):
| Stage | mean | p95 | Local / API |
|---|---|---|---|
| ASR | | | |
| Vision wait | | | |
| LLM first token | | | |
| First phrase ready | | | |
| TTS first byte | | | |
| **API/network subtotal (`remote_ms`)** | | | API |
| **Local subtotal (`local_ms`)** | | | local |

### 4.2 Interruption
| Metric | mean | median | p95 | n |
|---|---|---|---|---|
| Detection | | | | |
| Generation cancel | | | | |
| Server total | | | | |
| Browser playback stop | | | | |
| Stale chunks after interrupt (total) | | | | |

### 4.3 Visual buffering
| Sequence | Captured | Processed | Kept | Discarded % | Scene retention % | ms / frame |
|---|---|---|---|---|---|---|
| static | | | | | | |
| moving | | | | | | |
| scene_cuts | | | | | | |
| live webcam session | | | | | n/a | |

Parameter sweep observations: TODO

### 4.4 Resources
| Sessions | CPU % mean / p95 | RSS MB | GPU util % | GPU mem MB |
|---|---|---|---|---|
| 1 | | | | |
| 4 | | | | |

## 5. Discussion
- Where the latency budget goes, and which stage dominates: TODO
- Effect of `VAD_MIN_SILENCE_MS` on TTFAB vs. false end-of-turn rate: TODO
- Local vs. API trade-offs observed: TODO

## 6. Limitations
TODO (start from README → Known limitations; add anything observed in this run)

## 7. Future improvements
TODO (semantic end-of-turn detection, speculative LLM start on interim ASR, WebRTC/Opus transport, streaming neural TTS, ...)

## Appendix
- Raw files: `reports/results/*.csv`, `*.json`
- Environment block from the JSON files (`environment`): TODO
