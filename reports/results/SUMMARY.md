# Benchmark summary (generated 2026-12-13 21:07)

Values in ms: mean / median / p95 / min / max. *Class* = provenance of the providers that produced the measurements (REAL, MIXED or MOCK). MOCK and MIXED figures are not real-model performance.

> **No `latency_real` / `interruption_real` files exist**: no run had every provider real. In the build environment no LLM or VLM endpoint was reachable, so the LLM was a labelled token simulator. Run `python -m benchmarks.run_all` with real providers in `.env` to produce them.

## TTFAB

| File | Generated | Class | n ok | Headline metric | Value | < 500 ms | Providers |
|---|---|---|---|---|---|---|---|
| latency_mixed_baseline_fixed400 | 2026-12-13 19:16 | MIXED | 20/20 | ttfab_from_last_voice_ms | 767 / 759 / 805 / 736 / 815 | 0.0% | asr=sherpa_moonshine:sherpa-onnx-moonshine-tiny-en-int8/cpu [LOCAL], llm=simulated_http:simulator [MOCK], vlm=None, tts=sherpa_piper:en_US-amy-low/cpu [LOCAL] |
| latency_mixed_long_full_asr | 2026-12-13 20:59 | MIXED | 12/12 | ttfab_from_last_voice_ms | 620 / 605 / 781 / 524 / 956 | 0.0% | asr=sherpa_moonshine:sherpa-onnx-moonshine-tiny-en-int8/cpu [LOCAL], llm=simulated_http:simulator [MOCK], vlm=None, tts=sherpa_piper:en_US-amy-low/cpu [LOCAL] |
| latency_mixed_long_incremental | 2026-12-13 21:03 | MIXED | 12/12 | ttfab_from_last_voice_ms | 557 / 483 / 963 / 429 / 971 | 66.7% | asr=sherpa_moonshine:sherpa-onnx-moonshine-tiny-en-int8/cpu [LOCAL], llm=simulated_http:simulator [MOCK], vlm=None, tts=sherpa_piper:en_US-amy-low/cpu [LOCAL] |
| latency_mixed_no_speculation | 2026-12-13 19:14 | MIXED | 20/20 | ttfab_from_last_voice_ms | 710 / 719 / 828 / 569 / 831 | 0.0% | asr=sherpa_moonshine:sherpa-onnx-moonshine-tiny-en-int8/cpu [LOCAL], llm=simulated_http:simulator [MOCK], vlm=None, tts=sherpa_piper:en_US-amy-low/cpu [LOCAL] |
| latency_mixed_speculative | 2026-12-13 20:56 | MIXED | 20/20 | ttfab_from_last_voice_ms | 486 / 470 / 602 / 420 / 616 | 75.0% | asr=sherpa_moonshine:sherpa-onnx-moonshine-tiny-en-int8/cpu [LOCAL], llm=simulated_http:simulator [MOCK], vlm=None, tts=sherpa_piper:en_US-amy-low/cpu [LOCAL] |
| latency_mixed_speculative_no_tts_cache | 2026-12-13 21:01 | MIXED | 20/20 | ttfab_from_last_voice_ms | 517 / 503 / 588 / 456 / 654 | 45.0% | asr=sherpa_moonshine:sherpa-onnx-moonshine-tiny-en-int8/cpu [LOCAL], llm=simulated_http:simulator [MOCK], vlm=None, tts=sherpa_piper:en_US-amy-low/cpu [LOCAL] |
| latency_mock | 2026-12-13 19:21 | MOCK | 20/20 | ttfab_from_last_voice_ms | 434 / 431 / 464 / 417 / 473 | 100.0% | asr=mock:placeholder [MOCK], llm=mock:template [MOCK], vlm=None, tts=mock:tone-babble [MOCK] |
| latency_ws_mixed | 2026-12-13 19:18 | MIXED | 20/20 | client_e2e_ms | 516 / 519 / 542 / 480 / 546 | 25.0% | asr=sherpa_moonshine:sherpa-onnx-moonshine-tiny-en-int8/cpu [LOCAL], llm=simulated_http:simulator [MOCK], vlm=None, tts=sherpa_piper:en_US-amy-low/cpu [LOCAL] |

## Interruption

| File | Class | detection | generation cancel | server total | stale chunks |
|---|---|---|---|---|---|
| interruption_mixed | MIXED | 66 / 65 / 69 / 64 / 77 | 1 / 1 / 1 / 0 / 2 | 67 / 66 / 69 / 65 / 78 | 0 |
| interruption_mock | MOCK | 65 / 65 / 66 / 63 / 66 | 0 / 0 / 1 / 0 / 1 | 65 / 65 / 66 / 63 / 67 | 0 |

## Browser end-to-end (browser_e2e_mixed, MIXED)

- client_e2e_ms (last voiced capture → playback start): 614 / 612 / 658 / 537 / 663
- client_e2e_interrupt_ms (onset capture → playback stopped): 67 / 65 / 78 / 62 / 78
- client_stop_ms: 0 / 0 / 0 / 0 / 2; stale chunks: 0

## Frame filtering

| Sequence | Captured | Processed | Kept | Discarded % | Timely retention % |
|---|---|---|---|---|---|
| static | 300 | 38 | 4 | 98.67 | 100.0 |
| moving | 300 | 99 | 27 | 91.0 | 100.0 |
| scene_cuts | 300 | 38 | 10 | 96.67 | 100.0 |
| object_appears | 300 | 40 | 6 | 98.0 | 100.0 |
| corner_object | 300 | 39 | 5 | 98.33 | 100.0 |
| lighting | 300 | 38 | 4 | 98.67 | 100.0 |
| lighting_object | 300 | 38 | 4 | 98.67 | 100.0 |
| camera_pan | 300 | 87 | 12 | 96.0 | 84.6 |
| repeated | 300 | 2 | 2 | 99.33 | 100.0 |

Pre-upgrade (global-only) ablation: null

## Endpointing study (false termination and latency reported separately)

| Policy | False termination % (all conditions) | Endpoint latency ms mean / p95 |
|---|---|---|
| fixed_300 | 38.9 | 337.67 / 399.31 |
| fixed_400 | 22.2 | 448.03 / 516.3 |
| fixed_600 | 11.3 | 629.92 / 690.05 |
| adaptive+cue | 2.8 | 627.46 / 994.13 |
| adaptive+cue_no_gate | 4.3 | 528.77 / 1019.84 |

| Policy | Condition | missed % | false termination % | latency mean / p95 | spurious starts |
|---|---|---|---|---|---|
| fixed_400 | speed_slow | 0.0 | 0.0 | 440.97 / 462.35 | 0 |
| fixed_400 | speed_normal | 0.0 | 0.0 | 400.78 / 432.73 | 0 |
| fixed_400 | speed_fast | 0.0 | 0.0 | 419.22 / 467.73 | 0 |
| fixed_400 | short | 0.0 | 0.0 | 418.95 / 463.65 | 0 |
| fixed_400 | long | 0.0 | 33.3 | 409.85 / 450.75 | 0 |
| fixed_400 | hesitation | 0.0 | 31.2 | 445.47 / 471.55 | 0 |
| fixed_400 | continuation | 0.0 | 58.3 | 448.52 / 476.34 | 0 |
| fixed_400 | restart | 0.0 | 50.0 | 432.1 / 440.24 | 0 |
| fixed_400 | noise_pink | 0.0 | 0.0 | 491.45 / 566.25 | 0 |
| fixed_400 | noise_speech | 16.7 | 0.0 | 560.5 / 973.5 | 1 |
| adaptive+cue | speed_slow | 0.0 | 0.0 | 440.97 / 462.35 | 0 |
| adaptive+cue | speed_normal | 0.0 | 0.0 | 400.78 / 432.73 | 0 |
| adaptive+cue | speed_fast | 0.0 | 0.0 | 419.22 / 467.73 | 0 |
| adaptive+cue | short | 0.0 | 0.0 | 418.95 / 463.65 | 0 |
| adaptive+cue | long | 0.0 | 33.3 | 425.85 / 481.15 | 0 |
| adaptive+cue | hesitation | 0.0 | 6.2 | 681.09 / 848.1 | 0 |
| adaptive+cue | continuation | 0.0 | 0.0 | 797.05 / 989.97 | 0 |
| adaptive+cue | restart | 0.0 | 0.0 | 805.82 / 954.2 | 0 |
| adaptive+cue | noise_pink | 0.0 | 0.0 | 576.78 / 916.95 | 0 |
| adaptive+cue | noise_speech | 16.7 | 0.0 | 982.9 / 1481.8 | 1 |
| adaptive+cue_no_gate | speed_normal | 0.0 | 0.0 | 400.78 / 432.73 | 0 |
| adaptive+cue_no_gate | short | 0.0 | 0.0 | 418.95 / 463.65 | 0 |
| adaptive+cue_no_gate | long | 0.0 | 33.3 | 425.85 / 481.15 | 0 |
| adaptive+cue_no_gate | noise_pink | 0.0 | 0.0 | 576.78 / 916.95 | 0 |
| adaptive+cue_no_gate | noise_speech | 66.7 | 0.0 | 1201.05 / 1508.72 | 1 |

## Incremental (segment-cached) ASR, real Moonshine

- synthetic (n=6): WER full 0.223 vs incremental 0.184; critical-path decode ms 201 / 202 / 216 / 183 / 218 vs 95 / 105 / 116 / 56 / 117
- human (n=3): WER full 0.044 vs incremental 0.044; critical-path decode ms 310 / 202 / 539 / 152 / 576 vs 295 / 223 / 523 / 105 / 556

**Critical path before** (median ms after last voiced audio): {"turn_start": 171.8, "asr_start": 171.9, "asr_end": 317.3, "llm_request": 317.4, "released": 422.4, "llm_first_token": 441.2, "first_phrase": 456.5, "tts_request": 456.6, "tts_first_byte": 507.7, "first_audio_sent": 507.8}; event-loop lag p95 1.16 ms

**Critical path after** (median ms after last voiced audio): {"turn_start": 171.7, "asr_start": 171.8, "asr_end": 310.6, "llm_request": 310.8, "released": 421.9, "llm_first_token": 434.5, "first_phrase": 449.4, "tts_request": 449.5, "tts_first_byte": 461.1, "first_audio_sent": 461.1}; event-loop lag p95 1.17 ms

## Resources

- 4 sessions, class MIXED: CPU % 118 / 163 / 199 / 0 / 209, RSS MB 425 / 467 / 480 / 141 / 480, GPU: GPU not available / not detected
- micro: {"silero_ms_per_32ms_window": 0.1366, "frame_filter_ms_per_frame_320x240": 0.717}
