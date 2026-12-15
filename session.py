"""Per-connection real-time session: the event-driven orchestrator.

Data flow (all asyncio, nothing sequential that can overlap)::

    mic PCM (+capture ts) ─► AudioIngestor ─► VADProcessor ─┬─ speech_start ─► barge-in, VLM refresh,
                                                            │                  streaming-ASR start
                                                            ├─ pause (160 ms) ─► SPECULATIVE turn
                                                            ├─ resume ─────────► discard speculation
                                                            └─ speech_end ─────► release (or start) turn
    webcam JPEG ─► VideoIngestor (bounded) ─► FrameFilter (thread) ─► VisualContextManager (bg captions)

    Turn:  [ASR ‖ visual context] ─► (visual question? frames→LLM or VLM QA) ─► LLM stream
           ─► PhraseChunker ─► TTS worker ─► AudioStreamer ─► WS

**Speculative turns.** When the user pauses for ``SPECULATIVE_PAUSE_MS`` the full
pipeline starts on the audio so far, but its output (transcript, text deltas,
audio) is held behind ``turn.released``. If the user keeps talking, the turn is
discarded without anything reaching the client. If the pause becomes a
confirmed endpoint, the held output is flushed at once. The ASR/LLM/TTS latency
is therefore hidden inside the endpoint wait. The transcript from the
speculative ASR also feeds the adaptive endpoint policy.

**Clocks.** ``ttfab_from_last_voice_ms`` (server) runs from the end of the last
voiced VAD window to the first audio byte sent. With timestamped audio the
browser computes ``client_e2e_ms``: last voiced sample (capture clock) → playback
start, i.e. everything except device input/output latency.
"""
from __future__ import annotations

import asyncio
import re
import json
import logging
import struct
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Optional

import numpy as np

from config import Settings
from inference.conversation import ConversationManager, PhraseChunker
from inference.providers import Providers
from ingestion.audio_stream import AudioIngestor
from ingestion.endpointing import EndpointPolicy
from ingestion.vad import VADEvent, VADProcessor, WINDOW, WINDOW_MS, create_vad_backend
from ingestion.video_stream import VideoIngestor
from interruption.barge_in import Turn, TurnManager, TurnState
from speech.audio_streamer import AudioStreamer
from speech.incremental_asr import IncrementalTranscriber
from vision.frame_filter import FrameDecision, FrameFilter, FrameFilterConfig, VisualBuffer
from vision.visual_context import VisualContextManager, is_visual_question

log = logging.getLogger(__name__)

MSG_AUDIO = 0x01  # [0x01][PCM16LE]
MSG_VIDEO = 0x02  # [0x02][JPEG]
MSG_AUDIO_TS = 0x03  # [0x03][f64 LE capture time of last sample, ms, client clock][PCM16LE]
MIN_UTTERANCE_S = 0.25


def background_captions(settings: Settings, providers: Providers) -> bool:
    """Whether to run background VLM captions (see ``vlm_caption_mode``)."""
    mode = str(settings.vlm_caption_mode).lower()
    if mode in ("background", "on", "true"):
        return True
    if mode in ("off", "false", "none"):
        return False
    llm = providers.llm
    vl = getattr(providers, "vision_llm", None)
    llm_sees = (llm is not None and getattr(llm, "vision", False) and not llm.info.mock) or (
        vl is not None and getattr(vl, "vision", False))
    return not (getattr(providers, "vlm_shared_with_llm", False) and llm_sees)


_WORD = re.compile(r"[a-z0-9']+")


def is_echo(heard: str, spoken: str, min_ratio: float = 0.75) -> bool:
    """Whether a transcript is the assistant's own speech coming back through the mic:
    its words appear, in order, within what the assistant had just said."""
    h = _WORD.findall(heard.lower())
    a = _WORD.findall(spoken.lower())
    if not h or not a or len(h) > len(a) + 1:
        return False
    best = 0
    for i in range(max(1, len(a) - len(h) + 1)):
        window = a[i:i + len(h)]
        best = max(best, sum(1 for x, y in zip(h, window) if x == y))
    return best / len(h) >= min_ratio


class LLMFirstTokenTimeout(RuntimeError):
    """The LLM produced no token before the first-token deadline."""


@dataclass
class TurnTimings:
    turn_id: int
    source: str  # "voice" | "text"
    speech_end_t: float  # endpoint decision (server clock)
    last_voiced_t: Optional[float] = None  # end of last voiced window (server clock)
    last_voiced_client_ms: Optional[float] = None
    utterance_s: Optional[float] = None
    speculative: bool = False
    endpoint_ms: Optional[float] = None
    endpoint_reason: str = ""
    asr_ms: Optional[float] = None
    asr_tail_s: Optional[float] = None  # audio actually decoded at the pause
    asr_reused_s: Optional[float] = None  # audio whose transcript was reused from cache
    vision_wait_ms: Optional[float] = None
    vision_qa_ms: Optional[float] = None
    visual_question: bool = False
    frames_used: list = field(default_factory=list)  # frames given to VLM/LLM, time rel. to utterance start
    caption_stale: bool = False
    tts_cached: bool = False  # first phrase served from the opener cache
    vision_qa_skipped: bool = False  # fresh caption used instead of a serial VQA call
    caption_age_s: Optional[float] = None
    images_to_llm: bool = False
    visual_available: bool = False
    llm_request_t: Optional[float] = None
    llm_ttft_ms: Optional[float] = None
    first_phrase_ms: Optional[float] = None  # from endpoint decision (≤0 if ready before it)
    tts_first_byte_ms: Optional[float] = None  # from first phrase request
    ttfab_ms: Optional[float] = None  # endpoint decision -> first audio byte sent
    ttfab_from_last_voice_ms: Optional[float] = None  # last voiced audio -> first byte (server)
    total_ms: Optional[float] = None
    remote_ms: float = 0.0  # API/network time on the critical path
    local_ms: Optional[float] = None
    interrupted: bool = False
    chunks_sent: int = 0
    providers: dict = field(default_factory=dict)  # providers that actually produced this turn
    fallback: bool = False  # a mock fallback produced part of this turn
    mock: bool = False
    client_ttfab_ms: Optional[float] = None  # browser: endpoint event -> playback start
    client_e2e_ms: Optional[float] = None  # browser: last voiced capture -> playback start
    error: Optional[str] = None
    error_stage: Optional[str] = None
    spoken_text: str = ""  # phrases handed to TTS so far (what the user may have heard)
    echo: bool = False  # this turn's speech was the assistant's own voice
    caption_preempted: bool = False  # a background caption was cancelled for this turn
    llm_image_policy: Optional[str] = None
    trace: dict = field(default_factory=dict)  # stage -> ms after the last voiced audio (server clock)

    def mark(self, stage: str) -> None:
        self._marks = getattr(self, "_marks", {})
        self._marks.setdefault(stage, time.perf_counter())

    def as_dict(self) -> dict:
        marks = getattr(self, "_marks", {})
        if marks and self.last_voiced_t is not None:
            self.trace = {k: round((v - self.last_voiced_t) * 1000, 1)
                          for k, v in sorted(marks.items(), key=lambda kv: kv[1])}
        d = asdict(self)
        for k in ("speech_end_t", "last_voiced_t", "llm_request_t"):
            d.pop(k)
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()}


class Session:
    def __init__(self, settings: Settings, providers: Providers,
                 send_text: Callable[[str], Awaitable[None]],
                 send_bytes: Callable[[bytes], Awaitable[None]],
                 on_record: Optional[Callable[[str, dict], None]] = None) -> None:
        self.s = settings
        self.p = providers
        self._send_text_raw = send_text
        self._send_bytes_raw = send_bytes
        self._on_record = on_record or (lambda kind, rec: None)
        self._lock = asyncio.Lock()
        self.closed = False

        self.audio = AudioIngestor(settings.input_sample_rate)
        self.endpoint = EndpointPolicy(settings.endpoint_mode, settings.vad_min_silence_ms,
                                       settings.endpoint_min_ms, settings.endpoint_max_ms)
        self.vad = VADProcessor(
            create_vad_backend(settings.vad_backend, settings.vad_model_path, providers.device),
            threshold=settings.vad_threshold, neg_threshold=settings.vad_neg_threshold,
            min_speech_ms=settings.vad_min_speech_ms, min_silence_ms=settings.vad_min_silence_ms,
            preroll_ms=settings.vad_preroll_ms, max_utterance_s=settings.vad_max_utterance_s,
            pause_ms=settings.speculative_pause_ms if settings.speculative_turns else 0,
            near_field_gate=settings.vad_near_field_gate)
        self.filter = FrameFilter(
            FrameFilterConfig(settings.video_sample_fps, settings.frame_dup_hamming,
                              settings.frame_similarity_threshold, settings.frame_scene_threshold,
                              settings.frame_keepalive_s, settings.frame_local_threshold,
                              min_sample_fps=settings.frame_min_sample_fps,
                              max_keep_rate=settings.frame_max_keep_rate,
                              pan_keep_frac=settings.frame_pan_keep_frac),
            VisualBuffer(settings.frame_buffer_size))
        self.visual = VisualContextManager(
            self.filter, providers.vlm, settings.vlm_min_interval_s, settings.frame_max_for_vlm,
            shared_with_llm=getattr(providers, "vlm_shared_with_llm", False),
            max_duty=settings.vlm_max_duty, busy=self._conversation_busy,
            backoff_max_s=settings.vlm_error_backoff_max_s,
            background=background_captions(settings, providers))
        self.visual.llm_sees = self._image_llm() is not None
        self.video = VideoIngestor(self.filter, settings.frame_queue_size, self._on_frame)
        self.turns = TurnManager()
        self.conv = ConversationManager(settings.system_prompt, settings.max_history_turns)
        self.streamer = AudioStreamer(self._send_audio, settings.tts_chunk_ms)
        self.timings: dict[int, TurnTimings] = {}
        self.spec_stats = {"started": 0, "released": 0, "discarded": 0, "restarted": 0}
        self._carry_text = ""
        self._carry_until = 0.0  # the carried words expire (never join an unrelated turn)
        self.merge_stats = {"merged": 0, "not_merged_gap": 0, "carry_dropped": 0}
        self._last_barge: Optional[dict] = None
        self.echo_stats = {"detected": 0}
        self._barge_armed = True
        self._voiced_run = 0
        self._voiced_onset: tuple[Optional[float], Optional[float]] = (None, None)
        self._utt_onset_t: Optional[float] = None  # server time the current utterance began
        self._asr_stream = None
        self._asr_fed_windows = 0
        self.inc_asr = (IncrementalTranscriber(providers.asr, settings.asr_background_s)
                        if providers.asr is not None and settings.incremental_asr
                        and not getattr(providers.asr, "streaming", False) else None)
        self._last_partial_t = 0.0
        self._last_video_stats = 0.0
        self._close_task: Optional[asyncio.Future] = None
        self._bg_tasks: set[asyncio.Task] = set()
        self.inbound = {"messages": 0, "last_wait_ms": 0.0, "max_wait_ms": 0.0, "max_queued": 0}

    # ------------------------------------------------------------------ I/O
    def note_inbound_wait(self, waited_s: float, queued: int) -> None:
        """Time a message spent queued before processing (set by the WebSocket worker)."""
        self.inbound["last_wait_ms"] = round(waited_s * 1000, 1)
        self.inbound["max_wait_ms"] = max(self.inbound["max_wait_ms"], self.inbound["last_wait_ms"])
        self.inbound["max_queued"] = max(self.inbound["max_queued"], queued)
        self.inbound["messages"] += 1

    def _image_llm(self):
        """The model that answers turns with camera frames attached, if any: a separate
        VISION_LLM_MODEL, else the main LLM when it can see."""
        vl = getattr(self.p, "vision_llm", None)
        if vl is not None and getattr(vl, "vision", False):
            return vl
        llm = self.p.llm
        if llm is not None and getattr(llm, "vision", False) and not llm.info.mock:
            return llm
        return None

    def _conversation_busy(self) -> bool:
        """User speaking, or a turn not yet finished: background captions must wait."""
        if getattr(self, "vad", None) is not None and self.vad.in_speech:
            return True
        cur = self.turns.current if getattr(self, "turns", None) is not None else None
        return cur is not None and cur.state != TurnState.DONE and not cur.token.cancelled

    async def send_json(self, obj: dict[str, Any]) -> None:
        if self.closed:
            return
        try:
            async with self._lock:
                await self._send_text_raw(json.dumps(obj))
        except Exception:
            self.closed = True

    async def _tsend(self, turn: Turn, obj: dict[str, Any]) -> None:
        """Send a turn-scoped message, or hold it while a speculative turn is unreleased."""
        if turn.token.cancelled:
            return
        if turn.released.is_set():
            await self.send_json(obj)
        else:
            turn.pending.append(obj)

    async def _send_audio(self, frame: bytes) -> None:
        if self.closed:
            return
        try:
            async with self._lock:
                await self._send_bytes_raw(frame)
        except Exception:
            self.closed = True

    async def start(self) -> None:
        self.video.start()
        await self.send_json({
            "type": "ready", "providers": self.p.describe(), "vad": self.vad.backend.name,
            "mock": self.p.any_mock, "vision": self.visual.status,
            "config": {k: v for k, v in self.s.public_dict().items()
                       if k.startswith(("vad_", "video_", "frame_", "tts_chunk", "vision_mode",
                                        "barge", "endpoint", "speculative", "fallback_to_mock"))}})

    def begin_close(self, reason: str = "disconnect") -> None:
        """Synchronous part of closing (cannot be interrupted by cancellation): stop all
        sends, gate every turn's producers, reject further input."""
        self.closed = True
        self.turns.cancel_tokens(reason)

    async def close(self, reason: str = "disconnect") -> None:
        """Idempotent; safe to call concurrently; never raises. All callers await the
        same cleanup task, which is shielded so a cancelled caller cannot abort it."""
        self.begin_close(reason)
        if self._close_task is None:
            self._close_task = asyncio.ensure_future(self._do_close(reason))
        await asyncio.shield(self._close_task)

    async def _do_close(self, reason: str) -> None:
        steps = []
        if self.inc_asr is not None:
            steps.append(("background ASR", self._cancel_inc_asr))
        steps += [("turn tasks", lambda: self.turns.cancel_all(reason)),
                  ("session tasks", self._cancel_bg_tasks),
                  ("video ingestion", self.video.stop),
                  ("visual context", self.visual.close)]
        self._asr_stream = None
        for name, fn in steps:
            try:
                await fn()
            except asyncio.CancelledError:
                raise
            except Exception:  # cleanup must continue past any single failure
                log.exception("session cleanup step %r failed", name)

    async def _cancel_inc_asr(self) -> None:
        bg = self.inc_asr._bg
        self.inc_asr.reset()
        if bg is not None and not bg.done():
            await asyncio.wait([bg], timeout=0.5)

    def _spawn(self, coro) -> asyncio.Task:
        """Fire-and-forget work owned by this session (cancelled on close)."""
        task = asyncio.ensure_future(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def _cancel_bg_tasks(self) -> None:
        tasks = [t for t in self._bg_tasks if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=0.5)

    # ------------------------------------------------------------- dispatch
    async def handle_bytes(self, data: bytes) -> None:
        if not data or self.closed:
            return
        kind = data[0]
        if kind == MSG_AUDIO:
            await self.on_audio(data[1:])
        elif kind == MSG_AUDIO_TS:
            if len(data) < 9:
                return
            (client_ms,) = struct.unpack_from("<d", data, 1)
            await self.on_audio(data[9:], client_ms)
        elif kind == MSG_VIDEO:
            self.video.push(data[1:])
        else:
            log.debug("unknown binary message type %s", kind)

    async def handle_text(self, raw: str) -> None:
        if self.closed:
            return
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await self.send_json({"type": "error", "message": "invalid JSON"})
            return
        t = msg.get("type")
        if t == "ping":
            await self.send_json({"type": "pong", "t": msg.get("t")})
        elif t == "text":  # typed input: bypasses mic/VAD/ASR, still uses vision+LLM+TTS
            text = str(msg.get("text", "")).strip()[:500]
            if text:
                await self.turns.discard_speculative()
                if self.turns.assistant_active:
                    await self.interrupt("text_input")
                self._start_turn(None, text, None, "text")
        elif t == "playback_started":
            tm = self.timings.get(int(msg.get("turn_id", -1)))
            if tm:
                for k in ("client_ttfab_ms", "client_e2e_ms"):
                    if msg.get(k) is not None:
                        setattr(tm, k, float(msg[k]))
                self._on_record("client_turn", {"turn_id": tm.turn_id, "client_ttfab_ms": tm.client_ttfab_ms,
                                                "client_e2e_ms": tm.client_e2e_ms, "mock": tm.mock,
                                                "providers": tm.providers})
        elif t == "playback_stopped":
            self._on_record("client_interrupt", {
                "turn_id": msg.get("turn_id"), "client_stop_ms": msg.get("client_stop_ms"),
                "client_e2e_interrupt_ms": msg.get("client_e2e_interrupt_ms"),
                "rtt_ms": msg.get("rtt_ms"), "mock": self.p.any_mock})
        elif t == "interrupt":  # manual stop button
            await self.interrupt("manual")
        elif t == "reset":
            await self.turns.discard_speculative()
            await self.interrupt("reset")
            self.conv.clear()
            await self.send_json({"type": "reset_ok"})
        else:
            await self.send_json({"type": "error", "message": f"unknown message type {t!r}"})

    # ------------------------------------------------------------------ audio
    async def on_audio(self, payload: bytes, client_ms: Optional[float] = None) -> None:
        now = time.perf_counter()
        samples = self.audio.ingest(payload, now)
        if samples.size == 0:
            return
        events = self.vad.process(samples, now, client_ms)
        # Fast barge-in: a short voiced run while the assistant is audible
        # interrupts before the full speech_start debounce.
        if self.vad.last_prob >= self.s.vad_threshold:
            if self._voiced_run == 0:
                chunk_s = len(samples) / 16000
                self._voiced_onset = (now - chunk_s,
                                      None if client_ms is None else client_ms - chunk_s * 1000)
            self._voiced_run += len(samples)
        elif not self.vad.in_speech:
            self._voiced_run = 0
            self._barge_armed = True
        if (self._barge_armed and self.turns.assistant_active
                and self._voiced_run / 16 >= self.s.barge_in_min_speech_ms):
            self._barge_armed = False
            await self.interrupt("barge_in", *self._voiced_onset)
        for ev in events:
            await self._on_vad_event(ev)
        self._feed_streaming_asr()
        # First window of a short in-utterance silence: transcribe a long pending tail ahead.
        if self.inc_asr is not None and self.vad.in_speech and self.vad.silence_windows == 3:
            self.inc_asr.maybe_background(self.vad.current_utterance())

    def _feed_streaming_asr(self) -> None:
        if self._asr_stream is None or not self.vad.in_speech:
            return
        tail = self.vad.utterance_since(self._asr_fed_windows)
        if tail.size:
            self._asr_fed_windows = self.vad.utterance_windows()
            partial = self._asr_stream.accept(tail)
            now = time.perf_counter()
            if partial and now - self._last_partial_t > 0.15:
                self._last_partial_t = now
                self._spawn(self.send_json({"type": "transcript", "final": False, "text": partial}))

    async def _on_vad_event(self, ev: VADEvent) -> None:
        if ev.type == "speech_start":
            self._utt_onset_t = ev.voiced_onset_t
            await self.send_json({"type": "vad", "event": "speech_start"})
            self.visual.preempt()  # shared server: the user's turn gets the model
            self.visual.refresh()  # speculative caption while the user talks (not if shared)
            if self.turns.assistant_active:
                await self.interrupt("barge_in", ev.voiced_onset_t, ev.voiced_onset_client_ms)
            self.vad.min_silence_ms = int(self.endpoint.initial(self.vad.pauses_ms).endpoint_ms)
            if self.inc_asr is not None:
                self.inc_asr.reset()
            if self.p.asr is not None and getattr(self.p.asr, "streaming", False):
                self._asr_stream = self.p.asr.start()
                self._asr_fed_windows = 0
        elif ev.type == "pause":
            await self.send_json({"type": "vad", "event": "pause", "silence_ms": ev.silence_ms})
            dur = 0 if ev.audio is None else len(ev.audio) / 16000
            if dur >= MIN_UTTERANCE_S and self.p.asr is not None:
                text = None
                if self._asr_stream is not None:
                    text = self._asr_stream.last_partial or None
                    if text is None:
                        return
                self._start_turn(ev.audio, text, ev, "voice", speculative=True)
        elif ev.type == "resume":
            turn = await self.turns.discard_speculative()
            if turn is not None:
                self.spec_stats["discarded"] += 1
                # its transcript covers the utterance up to the pause (cut in silence): reuse it
                done = getattr(turn, "asr_done", None)
                if self.inc_asr is not None and done is not None:
                    self.inc_asr.cache(*done)
                await self.send_json({"type": "speculation_cancelled", "turn_id": turn.id})
            self.vad.min_silence_ms = int(self.endpoint.initial(self.vad.pauses_ms).endpoint_ms)
        elif ev.type == "speech_end":
            dur = 0 if ev.audio is None else len(ev.audio) / 16000
            final_text = None
            if self._asr_stream is not None:
                tail = ev.audio[self._asr_fed_windows * WINDOW:] if ev.audio is not None else None
                if tail is not None and tail.size:
                    self._asr_stream.accept(tail)
                final_text = self._asr_stream.finalize()
                self._asr_stream = None
            await self.send_json({"type": "vad", "event": "speech_end", "duration_s": round(dur, 2),
                                  "endpoint_ms": ev.endpoint_ms})
            spec = self.turns.current
            if spec is not None and spec.speculative and not spec.released.is_set() and spec.active:
                if final_text is not None and final_text != spec.user_text and spec.user_text:
                    await self.turns.discard_speculative("asr_final_differs")
                    self.spec_stats["restarted"] += 1
                else:
                    await self._release(spec, ev)
                    return
            if dur < MIN_UTTERANCE_S or (final_text is not None and not final_text):
                self._drop_carry("interrupting speech produced no turn")
            if dur >= MIN_UTTERANCE_S:
                if final_text is not None and not final_text:
                    return
                turn = self._start_turn(ev.audio if final_text is None else None, final_text, ev, "voice")
                await self._release(turn, ev)

    async def _on_frame(self, d: FrameDecision) -> None:
        await self.visual.on_decision(d)
        now = time.perf_counter()
        if now - self._last_video_stats > 1.0:
            self._last_video_stats = now
            await self.send_json({"type": "video_stats", **self.filter.stats(),
                                  "ingest": self.video.stats.as_dict(), "vision": self.visual.status})

    # ----------------------------------------------------------- interruption
    async def interrupt(self, reason: str, voiced_onset_t: Optional[float] = None,
                        onset_client_ms: Optional[float] = None) -> None:
        turn = self.turns.current
        if turn is None or not turn.audible:
            return
        # Continuation merge: if the user resumes speaking within MERGE_WINDOW_S of the
        # end of their previous input, the endpoint most likely cut a hesitation: their
        # earlier words are carried into the next turn and the cut exchange leaves the
        # history. The gap is measured from the previous input's last voiced sample (or
        # the time a typed message arrived) to the new speech onset. It used to be
        # unbounded while the reply had not started yet, so with a slow model almost
        # every new utterance was merged into the previous one.
        tm_prev = self.timings.get(turn.id)
        prev_end = None
        if tm_prev is not None:
            prev_end = tm_prev.last_voiced_t if tm_prev.last_voiced_t is not None else tm_prev.speech_end_t
        onset = voiced_onset_t if voiced_onset_t is not None else time.perf_counter()
        gap = None if prev_end is None else onset - prev_end
        # ... and only if the user had not been listening to the reply yet: speech that
        # starts well after the reply became audible is a reaction to it, not a resumed
        # sentence ("Hello" -> reply "Hello" -> "Hello" again was merged into one turn).
        heard_s = None if turn.first_audio_t is None else onset - turn.first_audio_t
        merge = (bool(turn.user_text) and reason == "barge_in" and gap is not None
                 and gap <= self.s.merge_window_s
                 and (heard_s is None or heard_s <= self.s.merge_max_heard_ms / 1000))
        if reason == "barge_in" and turn.first_audio_t is not None and tm_prev is not None:
            # remembered for the echo check once the interrupting speech is transcribed
            self._last_barge = {"t": onset, "turn_id": turn.id, "spoken": tm_prev.spoken_text}
        log.debug("merge check: gap=%s window=%s", gap, self.s.merge_window_s)
        if reason == "barge_in" and turn.user_text and not merge:
            self.merge_stats["not_merged_gap"] += 1

        async def notify(t: Turn) -> None:
            await self.send_json({"type": "interrupt", "turn_id": t.id, "reason": reason,
                                  "onset_client_ms": onset_client_ms})

        m = await self.turns.interrupt(reason, voiced_onset_t, notify)
        if m is not None and merge:
            self._carry_text = turn.user_text
            self._carry_until = time.perf_counter() + self.s.merge_carry_ttl_s
            self.merge_stats["merged"] += 1
            tm0 = self.timings.get(turn.id)
            if tm0 is not None and tm0.last_voiced_t is not None and voiced_onset_t is not None:
                # the endpoint cut a hesitation of this length: teach the adaptive policy,
                # but only pauses a longer endpoint could have bridged. A longer gap would
                # pin the endpoint at its maximum for the rest of the session (seen as a
                # constant 900 ms endpoint wait) without preventing the next merge.
                pause_ms = (voiced_onset_t - tm0.last_voiced_t) * 1000
                if pause_ms <= self.s.endpoint_max_ms:
                    self.vad.pauses_ms.append(pause_ms)
            self.conv.history = [h for h in self.conv.history if h.turn_id != turn.id]
            await self.send_json({"type": "turn_merged", "turn_id": turn.id,
                                  "gap_ms": round(gap * 1000) if gap is not None else None})
        if m is not None:
            if turn.id in self.timings:
                self.timings[turn.id].interrupted = True
            rec = m.as_dict() | {"chunks_after_cancel": turn.chunks_after_cancel,
                                 "mock": self.p.any_mock, "providers": self.p.labels(),
                                 "onset_client_ms": onset_client_ms}
            self._on_record("interrupt", rec)
            await self.send_json({"type": "interrupt_metrics", **rec})

    # ------------------------------------------------------------------ turns
    def _start_turn(self, audio: Optional[np.ndarray], text: Optional[str], ev: Optional[VADEvent],
                    source: str, speculative: bool = False) -> Turn:
        turn = self.turns.new_turn(speculative=speculative)
        now = time.perf_counter()
        tm = TurnTimings(turn.id, source, ev.t if ev else now, mock=self.p.any_mock,
                         speculative=speculative)
        if ev is not None:
            tm.last_voiced_t, tm.last_voiced_client_ms = ev.last_voiced_t, ev.last_voiced_client_ms
            tm.utterance_s = None if ev.audio is None else round(len(ev.audio) / 16000, 2)
        if text is not None:
            turn.user_text = text
        # turn window for frame association: the utterance (voice) or the last 2 s (typed)
        turn.window = ((self._utt_onset_t or now - 2.0) if ev is not None else now - 2.0,
                       ev.t if ev is not None else now)  # type: ignore[attr-defined]
        self.timings[turn.id] = tm
        tm.mark("turn_start")
        if speculative:
            self.spec_stats["started"] += 1
        task = asyncio.create_task(self._run_turn(turn, tm, audio, text), name=f"turn-{turn.id}")
        turn.tasks.append(task)
        return turn

    def _take_carry(self, source: str, turn: Turn) -> str:
        """Carried words for this turn, if any. Only a voice turn continues a cut
        utterance; a typed message or an expired carry clears it. A speculative turn
        may be discarded, so the carry is cleared only once the turn is released."""
        if not self._carry_text:
            return ""
        if source != "voice":
            self._drop_carry("typed message")
            return ""
        if time.perf_counter() > self._carry_until:
            self._drop_carry("expired")
            return ""
        turn._carry_used = True  # type: ignore[attr-defined]
        if turn.released.is_set():
            carry, self._carry_text = self._carry_text, ""
            return carry
        return self._carry_text

    def _drop_carry(self, why: str) -> None:
        if self._carry_text:
            log.info("dropping carried words %r: %s", self._carry_text[:40], why)
            self._carry_text = ""
            self.merge_stats["carry_dropped"] += 1

    async def _release(self, turn: Turn, ev: VADEvent) -> None:
        """Endpoint confirmed: re-time the turn and flush its held output."""
        tm = self.timings[turn.id]
        tm.speech_end_t = ev.t
        tm.last_voiced_t, tm.last_voiced_client_ms = ev.last_voiced_t, ev.last_voiced_client_ms
        tm.endpoint_ms = ev.endpoint_ms
        tm.mark("released")
        turn.released_t = time.perf_counter()
        if turn.speculative:
            self.spec_stats["released"] += 1
        await self.send_json({"type": "endpoint", "turn_id": turn.id, "endpoint_ms": ev.endpoint_ms,
                              "reason": tm.endpoint_reason or "initial",
                              "speculative": turn.speculative,
                              "last_voiced_client_ms": ev.last_voiced_client_ms})
        if turn.user_text and not getattr(turn, "_committed", False):
            self.conv.add_user(turn.user_text, turn.id)
            turn._committed = True  # type: ignore[attr-defined]
        if getattr(turn, "_carry_used", False):  # the released turn now owns the merged words
            self._carry_text = ""
        pending, turn.pending = turn.pending, []
        for obj in pending:
            await self.send_json(obj)
        turn.released.set()

    async def _run_turn(self, turn: Turn, tm: TurnTimings, audio: Optional[np.ndarray],
                        text: Optional[str]) -> None:
        generated: list[str] = []
        tts_task: Optional[asyncio.Task] = None
        try:
            if self.visual.preempt():
                tm.caption_preempted = True
            await self._tsend(turn, {"type": "turn_start", "turn_id": turn.id, "source": tm.source})
            w0, w1 = turn.window  # type: ignore[attr-defined]
            vis_task = asyncio.create_task(self.visual.get_context(0.15, w0, w1 + 0.3))
            turn.tasks.append(vis_task)
            if audio is not None:  # 1. ASR ‖ visual context
                if self.p.asr is None:
                    raise RuntimeError("speech recognition unavailable (no ASR provider)")
                tm.mark("asr_start")
                asr_call = self.inc_asr.transcribe(audio) if self.inc_asr is not None \
                    else self.p.asr.transcribe(audio)
                asr_task = asyncio.create_task(asr_call)
                turn.tasks.append(asr_task)
                res, vis = await asyncio.gather(asr_task, vis_task)
                tm.mark("asr_end")
                turn.asr_done = (len(audio), res.text)  # type: ignore[attr-defined]
                tm.asr_ms = res.ms
                tm.asr_tail_s = getattr(res, "tail_s", None)
                tm.asr_reused_s = getattr(res, "reused_s", None)
                tm.providers["asr"] = res.provider.label + (" (FALLBACK)" if res.fallback else "")
                tm.fallback |= res.fallback
                if res.provider.remote:
                    tm.remote_ms += res.ms
                user_text = res.text
            else:
                vis = await vis_task
                user_text = text or ""
                if tm.source == "voice" and self.p.asr is not None:
                    tm.providers["asr"] = self.p.asr.info.label
            tm.vision_wait_ms = vis.waited_ms
            tm.caption_age_s = None if vis.caption_age_s is None else round(vis.caption_age_s, 2)
            tm.frames_used = [{"id": f.id, "t_rel_s": round(f.t - w0, 2), "reason": f.reason} for f in vis.frames]
            tm.caption_stale = vis.caption_stale
            tm.visual_available = vis.available
            if not turn.released.is_set():  # speculative: let the transcript tune the endpoint
                d = self.endpoint.with_transcript(user_text, self.vad.pauses_ms)
                tm.endpoint_reason = d.reason
                if self.vad.in_speech:
                    self.vad.min_silence_ms = int(d.endpoint_ms)
            barge, self._last_barge = self._last_barge, None
            if (tm.source == "voice" and user_text and barge is not None
                    and time.perf_counter() - barge["t"] < 15.0 and is_echo(user_text, barge["spoken"])):
                # The "speech" that interrupted the reply was the reply itself, picked up
                # by the microphone (laptop speakers, echo cancellation not catching it).
                self.echo_stats["detected"] += 1
                log.warning("echo: %r matches the assistant's own words %r; not treated as user speech",
                            user_text, barge["spoken"][:60])
                await self.send_json({"type": "echo_detected", "turn_id": turn.id, "text": user_text,
                                      "interrupted_turn": barge["turn_id"]})
                user_text = ""
                tm.echo = True
            carry = self._take_carry(tm.source, turn)
            if carry:  # merged continuation of a cut turn
                user_text = (carry + " " + user_text).strip()
            turn.user_text = user_text
            if turn.released.is_set() and not getattr(turn, "_committed", False) and user_text:
                self.conv.add_user(user_text, turn.id)
                turn._committed = True  # type: ignore[attr-defined]
            await self._tsend(turn, {"type": "transcript", "final": True, "turn_id": turn.id,
                                     "text": user_text, "visual": vis.prompt_text(),
                                     "visual_available": vis.available})
            if not user_text:
                await turn.released.wait()
                turn.state = TurnState.DONE
                await self._tsend(turn, {"type": "turn_end", "turn_id": turn.id, "empty": True})
                return
            if self.p.llm is None:
                raise RuntimeError("language model unavailable (no LLM provider configured)")

            # 2. visual questions: frames straight to a vision LLM, or targeted VLM QA
            mode = self.s.vision_mode
            tm.visual_question = is_visual_question(user_text)
            wants_frames = mode == "direct" or (mode == "hybrid" and tm.visual_question)
            shared = self.visual.shared_with_llm
            stale = (vis.caption_age_s is None or vis.caption_age_s > self.s.vlm_qa_max_caption_age_s
                     or vis.caption_stale or not vis.available)
            # Images make the LLM's prefill far slower (seconds per image on a laptop).
            # With a fresh caption the text already covers the scene, so on a shared
            # server ("auto") frames are attached only when the caption is missing/stale.
            img_policy = self.s.llm_image_policy
            if img_policy == "auto":
                img_policy = "stale" if shared else "always"
            img_ok = img_policy == "always" or (img_policy == "stale" and stale)
            img_llm = self._image_llm()
            attach = bool(wants_frames and img_llm is not None and vis.frames and img_ok)
            turn_llm = img_llm if attach else self.p.llm  # text turns never wait for the vision model
            if turn_llm is not self.p.llm:
                tm.providers["llm"] = turn_llm.info.label
            tm.llm_image_policy = img_policy
            if attach and shared and len(vis.frames) > 1:
                vis.frames = vis.frames[-1:]  # one image: each costs a full encoder pass
            # Targeted VQA is serial after ASR (it needs the question), so it is only
            # used when the background caption cannot be trusted to cover the question.
            # On a shared server it would also queue in front of the LLM, so there it
            # runs only with VLM_QA_POLICY=always.
            qa_policy_ok = self.s.vlm_qa_policy == "always" or (
                self.s.vlm_qa_policy == "stale" and stale and not shared)
            tm.vision_qa_skipped = bool(wants_frames and not attach and not qa_policy_ok
                                        and img_policy != "never")
            if wants_frames and not attach and qa_policy_ok and self.visual.available and vis.frames:
                vis = await self.visual.ask(vis, user_text, self.s.vlm_qa_timeout_s)
                tm.vision_qa_ms = vis.answer_ms
                await self._tsend(turn, {"type": "visual_answer", "turn_id": turn.id,
                                         "answer": vis.answer, "ms": vis.answer_ms})
                if self.p.vlm is not None and getattr(self.p.vlm, "info").remote and vis.answer_ms:
                    tm.remote_ms += vis.answer_ms
            tm.images_to_llm = attach
            if self.p.vlm is not None:
                tm.providers["vlm"] = getattr(self.p.vlm, "info").label
            messages = self.conv.build_messages(user_text, vis, attach)
            if tm.visual_question and not vis.available and not attach:
                messages[0]["content"] += (" Visual understanding is currently unavailable: if asked "
                                           "about what is visible, say you cannot see right now.")

            # 3. LLM streaming feeding a concurrent TTS worker
            phrases: asyncio.Queue[Optional[str]] = asyncio.Queue()
            tts_task = asyncio.create_task(self._tts_worker(turn, tm, phrases))
            turn.tasks.append(tts_task)
            chunker = PhraseChunker(self.s.tts_first_phrase_words)
            tm.llm_request_t = time.perf_counter()
            tm.mark("llm_request")
            async for delta in self._llm_stream(turn, tm, messages, turn_llm):
                if turn.token.cancelled:
                    break
                if tm.llm_ttft_ms is None:
                    tm.mark("llm_first_token")
                    tm.llm_ttft_ms = (time.perf_counter() - tm.llm_request_t) * 1000
                    if turn_llm is self.p.llm:
                        used = self.p.llm.last_used
                        tm.providers["llm"] = used.label + (" (FALLBACK)" if self.p.llm.last_fallback else "")
                        tm.fallback |= self.p.llm.last_fallback
                    else:  # the vision model answered this turn
                        used = turn_llm.info
                    if used.remote:
                        tm.remote_ms += tm.llm_ttft_ms
                generated.append(delta)
                await self._tsend(turn, {"type": "assistant_delta", "turn_id": turn.id, "text": delta})
                for ph in chunker.feed(delta):
                    self._queue_phrase(tm, phrases, ph)
                if not chunker.first_emitted and (time.perf_counter() - tm.llm_request_t) * 1000 \
                        - tm.llm_ttft_ms > self.s.first_phrase_max_wait_ms:
                    ph = chunker.force_first(3)  # slow token rate: do not hold the first audio
                    if ph:
                        self._queue_phrase(tm, phrases, ph)
            tail = chunker.flush()
            if tail:
                self._queue_phrase(tm, phrases, tail)
            phrases.put_nowait(None)
            await tts_task
            await turn.released.wait()  # speculative turn may finish before the endpoint
            if not turn.token.cancelled:
                tm.total_ms = (time.perf_counter() - tm.speech_end_t) * 1000
                await self.send_json({"type": "turn_end", "turn_id": turn.id,
                                      "metrics": self._finalise(turn, tm)})
                # Generation is done but the browser may still be playing buffered audio:
                # stay SPEAKING until the estimated playback end so barge-in keeps working.
                if turn.first_audio_t is not None:
                    remaining = turn.first_audio_t + turn.audio_s + 0.15 - time.perf_counter()
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                turn.state = TurnState.DONE
                await self.send_json({"type": "playback_done", "turn_id": turn.id})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("turn %s failed: %s", turn.id, exc)
            tm.error = str(exc)[:300]
            if not turn.released.is_set() and not turn.token.cancelled:
                try:  # speculative turn failed: surface it once the endpoint confirms
                    await asyncio.wait_for(turn.released.wait(), 5.0)
                except asyncio.TimeoutError:
                    pass
            turn.state = TurnState.DONE
            await self._tsend(turn, {"type": "error", "turn_id": turn.id, "message": str(exc),
                                     "recoverable": True, "stage": tm.error_stage or "turn"})
            self._finalise(turn, tm)
        finally:
            if tts_task and not tts_task.done():
                tts_task.cancel()
            if turn.released.is_set() and (generated or turn.token.cancelled):
                self.conv.add_assistant("".join(generated), turn.id, turn.token.cancelled)
            if turn.token.cancelled and turn.released.is_set():
                tm.interrupted = True
                self._finalise(turn, tm)

    async def _llm_stream(self, turn: Turn, tm: TurnTimings, messages: list[dict], llm=None):
        """The LLM token stream with a first-token deadline and progress events.

        Before the first token nothing at all may arrive from the server (Ollama sends
        no headers while a request is queued or the model is loading), which previously
        surfaced after 30 s as a bare ``ReadTimeout`` with the UI stuck on "thinking".
        Now the client gets a ``status`` event every ``llm_status_interval_s`` and, at
        the deadline, a clear error; the request is closed so the server drops it."""
        deadline = self.s.llm_first_token_timeout_s
        interval = max(0.2, self.s.llm_status_interval_s)
        llm = llm or self.p.llm
        agen = llm.stream(messages).__aiter__()
        t0 = time.perf_counter()
        nxt: asyncio.Future = asyncio.ensure_future(agen.__anext__())
        try:
            while True:
                remaining = deadline - (time.perf_counter() - t0)
                if remaining <= 0:
                    tm.error_stage = "llm_first_token"
                    raise LLMFirstTokenTimeout(
                        f"The language model ({llm.info.label}) did not start answering "
                        f"within {deadline:.0f} s. It may still be loading, busy with another "
                        f"request{' (it also serves the vision captions)' if self.visual.shared_with_llm else ''}"
                        f", or too slow on this hardware. Please try again.")
                done, _ = await asyncio.wait({nxt}, timeout=min(interval, remaining))
                if done:
                    break
                if turn.token.cancelled:
                    return
                await self._tsend(turn, {
                    "type": "status", "turn_id": turn.id, "stage": "waiting_for_llm",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                    "deadline_ms": round(deadline * 1000),
                    "vision_shares_model": self.visual.shared_with_llm})
            try:
                first = nxt.result()
            except StopAsyncIteration:
                return
            yield first
            async for delta in agen:
                yield delta
        finally:
            if not nxt.done():
                nxt.cancel()
                try:
                    await nxt
                except (asyncio.CancelledError, StopAsyncIteration, Exception):
                    pass
            try:
                await agen.aclose()
            except Exception:  # closing a failed stream must not mask the turn's error
                pass

    def _queue_phrase(self, tm: TurnTimings, q: asyncio.Queue, phrase: str) -> None:
        tm.spoken_text = (tm.spoken_text + " " + phrase).strip()
        if getattr(tm, "_first_phrase_t", None) is None:
            tm._first_phrase_t = time.perf_counter()  # type: ignore[attr-defined]
            tm.mark("first_phrase")
        q.put_nowait(phrase)

    async def _tts_worker(self, turn: Turn, tm: TurnTimings, q: asyncio.Queue) -> None:
        tts = self.p.tts
        while True:
            phrase = await q.get()
            if phrase is None or turn.token.cancelled:
                return
            t_req = time.perf_counter()
            hits0 = getattr(tts, "hits", 0)
            tm.mark("tts_request")
            async for pcm in tts.stream(phrase):
                if turn.token.cancelled:
                    return
                if tm.tts_first_byte_ms is None:
                    tm.tts_cached = getattr(tts, "hits", 0) > hits0
                    tm.mark("tts_first_byte")
                    tm.tts_first_byte_ms = (time.perf_counter() - t_req) * 1000
                    tm.providers["tts"] = tts.active.info.label + (" (FALLBACK)" if tts.last_fallback else "")
                    tm.fallback |= tts.last_fallback
                    if tts.active.info.remote:
                        tm.remote_ms += tm.tts_first_byte_ms
                had_audio = turn.first_audio_t is not None
                await self.streamer.feed(turn, pcm, tts.sample_rate)  # blocks while unreleased
                if not had_audio and turn.first_audio_t is not None:
                    tm.mark("first_audio_sent")
                    tm.ttfab_ms = (turn.first_audio_t - tm.speech_end_t) * 1000
                    if tm.last_voiced_t is not None:
                        tm.ttfab_from_last_voice_ms = (turn.first_audio_t - tm.last_voiced_t) * 1000
                    await self.send_json({"type": "first_audio", "turn_id": turn.id,
                                          "ttfab_ms": round(tm.ttfab_ms, 1),
                                          "ttfab_from_last_voice_ms": None if tm.ttfab_from_last_voice_ms is None
                                          else round(tm.ttfab_from_last_voice_ms, 1)})
            await self.streamer.flush(turn, tts.sample_rate)

    def _finalise(self, turn: Turn, tm: TurnTimings) -> dict:
        if getattr(tm, "_recorded", False):
            return tm.as_dict()
        tm._recorded = True  # type: ignore[attr-defined]
        tm.chunks_sent = turn.chunks_sent
        fp = getattr(tm, "_first_phrase_t", None)
        if fp is not None:  # negative = first phrase was ready before the endpoint (speculation)
            tm.first_phrase_ms = (fp - tm.speech_end_t) * 1000
        if tm.ttfab_ms is not None:
            tm.local_ms = max(0.0, tm.ttfab_ms - tm.remote_ms)
        rec = tm.as_dict()
        self._on_record("turn", rec)
        return rec

    def stats(self) -> dict:
        return {"audio": self.audio.stats.as_dict(), "video": self.video.stats.as_dict(),
                "frames": self.filter.stats(), "vad_windows": self.vad.windows_processed,
                "speculation": self.spec_stats, "merges": self.merge_stats, "echo": self.echo_stats, "inbound": self.inbound, "vision": self.visual.stats(),
                "vad_avg_ms": round(1000 * self.vad.total_infer_s / max(1, self.vad.windows_processed), 4)}


__all__ = ["Session", "TurnTimings", "MSG_AUDIO", "MSG_AUDIO_TS", "MSG_VIDEO", "WINDOW_MS"]
