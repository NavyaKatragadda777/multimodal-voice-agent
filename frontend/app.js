// Real-time multimodal voice agent - browser client.
// Captures mic (AudioWorklet -> 16 kHz PCM16) and webcam (canvas -> JPEG),
// streams both over one WebSocket, plays turn-tagged PCM audio chunks and
// flushes playback immediately on barge-in.
"use strict";

const MSG_AUDIO_TS = 0x03, MSG_VIDEO = 0x02, AUDIO_CHUNK = 0x10;
const VIDEO_FPS = 8, VIDEO_W = 320, VIDEO_H = 240, JPEG_Q = 0.7;
const MAX_WS_BUFFER = 256 * 1024; // drop video frames when the socket is congested

const $ = (id) => document.getElementById(id);
const state = {
  ws: null, ctx: null, stream: null, worklet: null, videoTimer: null, pingTimer: null,
  playTurn: 0, cancelled: new Set(), sources: new Set(), nextTime: 0,
  speechEndAt: null, firstPlayed: new Set(), expectedSeq: new Map(), lastVoiced: new Map(),
  e2es: [], spec: { released: 0, discarded: 0, merged: 0 },
  played: 0, stale: 0, outOfOrder: 0, rtt: null, framesSent: 0, ttfabs: [],
  bubble: null, interimBubble: null, reconnects: 0, sessionId: 0,
};

// Per-connection playback state. Turn ids restart at 1 on every server session, so
// after a reconnect the old values made every new audio chunk look stale (dropped
// silently: the assistant "answered" in text but never spoke).
function resetSessionState() {
  stopPlayback();
  state.playTurn = 0;
  state.cancelled = new Set();
  state.firstPlayed = new Set();
  state.expectedSeq = new Map();
  state.lastVoiced = new Map();
  state.bubble = null;
  state.speechEndAt = null;
  state.sessionId++;
}

// ---------------------------------------------------------------- UI helpers
function pill(id, text, cls) { const el = $(id); el.textContent = text; el.className = "pill " + (cls || "off"); }
function logMsg(role, text, extra = "") {
  const d = document.createElement("div");
  d.className = `msg ${role} ${extra}`.trim();
  d.textContent = text;
  $("log").appendChild(d);
  $("log").scrollTop = $("log").scrollHeight;
  return d;
}
const fmt = (v) => (v === null || v === undefined ? "–" : `${Number(v).toFixed(1)} ms`);
function pct(arr, p) { if (!arr.length) return null; const s = [...arr].sort((a, b) => a - b); const k = (s.length - 1) * p; const lo = Math.floor(k), hi = Math.min(lo + 1, s.length - 1); return s[lo] + (s[hi] - s[lo]) * (k - lo); }
function updateChunkStats() { $("mChunks").textContent = `${state.played} / ${state.stale} / ${state.outOfOrder}`; }

// ------------------------------------------------------------- audio capture
const WORKLET_SRC = `
class Downsampler extends AudioWorkletProcessor {
  constructor() { super(); this.ratio = sampleRate / 16000; this.pos = 0; this.buf = new Int16Array(512); this.n = 0; this.prev = 0; this.peak = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    // Linear-interpolating resampler over ext = [prev, ch0..chN-1];
    // 'pos' is the fractional read index into ext, carried across blocks.
    let pos = this.pos;
    while (pos < ch.length) {
      const i = Math.floor(pos), f = pos - i;
      const a = i === 0 ? this.prev : ch[i - 1];
      const s = a + (ch[i] - a) * f;
      const v = Math.max(-1, Math.min(1, s));
      this.peak = Math.max(this.peak, Math.abs(v));
      this.buf[this.n++] = v * 32767;
      if (this.n === 512) { this.port.postMessage({pcm: this.buf.buffer, peak: this.peak}, [this.buf.buffer]); this.buf = new Int16Array(512); this.n = 0; this.peak = 0; }
      pos += this.ratio;
    }
    this.pos = pos - ch.length;
    this.prev = ch[ch.length - 1];
    return true;
  }
}
registerProcessor("downsampler", Downsampler);`;

function inputLatencyMs() {
  const tr = state.stream && state.stream.getAudioTracks()[0];
  const lat = tr && tr.getSettings ? tr.getSettings().latency : null;  // Chrome: seconds
  return lat != null ? lat * 1000 : null;
}

function showError(msg) {
  const b = $("errorBanner");
  b.textContent = msg; b.classList.remove("hidden");
  clearTimeout(state.errTimer);
  state.errTimer = setTimeout(() => b.classList.add("hidden"), 8000);
}

async function startAudio() {
  state.ctx = new AudioContext({ latencyHint: "interactive" });
  const url = URL.createObjectURL(new Blob([WORKLET_SRC], { type: "application/javascript" }));
  await state.ctx.audioWorklet.addModule(url);
  const src = state.ctx.createMediaStreamSource(state.stream);
  state.worklet = new AudioWorkletNode(state.ctx, "downsampler");
  state.worklet.port.onmessage = (e) => {
    $("level").style.width = Math.min(100, e.data.peak * 140) + "%";
    const ws = state.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    // Capture timestamp of the chunk's last sample on the browser clock: the moment the
    // worklet hands it over. This is slightly *late* (worklet->main hop, ~1 ms), so the
    // e2e numbers are never flattered by it. Device input latency is reported separately.
    const capMs = performance.now();
    const pcm = new Uint8Array(e.data.pcm);
    const out = new Uint8Array(pcm.length + 9);
    out[0] = MSG_AUDIO_TS;
    new DataView(out.buffer).setFloat64(1, capMs, true);
    out.set(pcm, 9);
    ws.send(out);
  };
  src.connect(state.worklet); // worklet output is not connected: capture only
}

// ------------------------------------------------------------- video capture
function startVideo() {
  const video = $("preview");
  const canvas = document.createElement("canvas");
  canvas.width = VIDEO_W; canvas.height = VIDEO_H;
  const g = canvas.getContext("2d");
  state.videoTimer = setInterval(() => {
    const ws = state.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN || video.readyState < 2) return;
    if (ws.bufferedAmount > MAX_WS_BUFFER) return; // client-side frame drop under congestion
    g.drawImage(video, 0, 0, VIDEO_W, VIDEO_H);
    canvas.toBlob(async (blob) => {
      if (!blob || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
      const jpeg = new Uint8Array(await blob.arrayBuffer());
      const out = new Uint8Array(jpeg.length + 1);
      out[0] = MSG_VIDEO; out.set(jpeg, 1);
      state.ws.send(out);
      state.framesSent++; $("vSent").textContent = state.framesSent;
    }, "image/jpeg", JPEG_Q);
  }, 1000 / VIDEO_FPS);
}

// ---------------------------------------------------------------- playback
function stopPlayback() {
  for (const s of state.sources) { try { s.stop(); } catch (_) {} }
  state.sources.clear();
  state.nextTime = 0;
}

function playChunk(buf) {
  const dv = new DataView(buf);
  if (dv.getUint8(0) !== AUDIO_CHUNK) return;
  const turn = dv.getUint32(4, true), seq = dv.getUint32(8, true), sr = dv.getUint32(12, true);
  // stale-chunk guard: never play audio of a cancelled or superseded turn
  if (state.cancelled.has(turn) || turn < state.playTurn) { state.stale++; updateChunkStats(); return; }
  if (turn > state.playTurn) { stopPlayback(); state.playTurn = turn; }
  const exp = state.expectedSeq.get(turn) ?? 0;
  if (seq !== exp) state.outOfOrder++;
  state.expectedSeq.set(turn, seq + 1);

  const pcm = new Int16Array(buf, 16);
  const f32 = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) f32[i] = pcm[i] / 32768;
  const ab = state.ctx.createBuffer(1, f32.length, sr);
  ab.copyToChannel(f32, 0);
  const src = state.ctx.createBufferSource();
  src.buffer = ab; src.connect(state.ctx.destination);
  const now = state.ctx.currentTime;
  const startAt = Math.max(now + 0.005, state.nextTime);
  src.start(startAt);
  state.nextTime = startAt + ab.duration;
  state.sources.add(src);
  src.onended = () => {
    state.sources.delete(src);
    if (!state.sources.size && state.playTurn === turn) pill("assistant", "assistant idle");
  };
  state.played++; updateChunkStats();
  pill("assistant", "assistant speaking", "on");
  if (!state.firstPlayed.has(turn)) {
    state.firstPlayed.add(turn);
    const playAtMs = performance.now() + (startAt - now) * 1000;
    const msg = { type: "playback_started", turn_id: turn };
    if (state.speechEndAt !== null) msg.client_ttfab_ms = playAtMs - state.speechEndAt;
    const lv = state.lastVoiced.get(turn);
    if (lv != null) {  // true end-to-end: last voiced sample (capture clock) -> playback start
      msg.client_e2e_ms = playAtMs - lv;
      state.e2es.push(msg.client_e2e_ms);
      $("mE2E").textContent = fmt(msg.client_e2e_ms);
      const a = state.e2es, mean = a.reduce((x, y) => x + y, 0) / a.length;
      $("mStats").textContent = `${mean.toFixed(0)} / ${pct(a, 0.5).toFixed(0)} / ${pct(a, 0.95).toFixed(0)} ms (${a.length})`;
    }
    send(msg);
  }
}

// --------------------------------------------------------------- messages
function send(obj) { if (state.ws && state.ws.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify(obj)); }

function onEvent(m) {
  switch (m.type) {
    case "ready": resetSessionState(); renderProviders(m); break;
    case "echo_detected":
      logMsg("sys", `ignored "${m.text}": the microphone picked up the assistant's own voice. ` +
        "Use headphones or lower the speaker volume to avoid self-interruption.");
      break;
    case "status":
      if (m.stage === "waiting_for_llm")
        pill("assistant", `waiting for model ${(m.elapsed_ms / 1000).toFixed(0)}s / ${(m.deadline_ms / 1000).toFixed(0)}s`, "busy");
      break;
    case "pong": {
      state.rtt = performance.now() - m.t;
      const outLat = state.ctx ? ((state.ctx.outputLatency || 0) + (state.ctx.baseLatency || 0)) * 1000 : null;
      $("mRtt").textContent = `${fmt(state.rtt)} / out ${fmt(outLat)} / in ${fmt(inputLatencyMs())}`; break;
    }
    case "vad":
      if (m.event === "speech_start") pill("speech", "user speaking", "on");
      else if (m.event === "pause") pill("speech", "pause (speculating)", "busy");
      else { pill("speech", "idle"); state.speechEndAt = performance.now(); }
      break;
    case "turn_start":
      pill("assistant", "thinking", "busy");
      if (m.source === "text") state.speechEndAt = performance.now();
      state.bubble = null; break;
    case "transcript":
      if (!m.final) {
        if (!state.interimBubble) state.interimBubble = logMsg("user", m.text, "interim");
        else state.interimBubble.textContent = m.text;
      } else {
        if (state.interimBubble) { state.interimBubble.remove(); state.interimBubble = null; }
        if (m.text) logMsg("user", m.text);
        if (m.visual) $("visual").textContent = "Visual context: " + m.visual;
        $("visualAnswer").textContent = "";
        pill("vision", m.visual_available ? "vision: available" : "vision: unavailable", m.visual_available ? "on" : "warn");
      }
      break;
    case "assistant_delta":
      if (!state.bubble) state.bubble = logMsg("assistant", "");
      state.bubble.textContent += m.text; $("log").scrollTop = $("log").scrollHeight; break;
    case "first_audio":
      $("mTtfab").textContent = fmt(m.ttfab_ms);
      $("mTtfabV").textContent = fmt(m.ttfab_from_last_voice_ms); break;
    case "endpoint":
      if (m.last_voiced_client_ms != null) state.lastVoiced.set(m.turn_id, m.last_voiced_client_ms);
      if (m.speculative) state.spec.released++;
      $("mEndpoint").textContent = `${m.endpoint_ms} ms (${m.reason}) / ${m.speculative ? "yes" : "no"}`;
      updateSpec(); break;
    case "speculation_cancelled": state.spec.discarded++; updateSpec(); break;
    case "turn_merged":
      state.spec.merged++; updateSpec();
      logMsg("sys", "continuation detected: merging with your previous words"); break;
    case "visual_answer":
      $("visualAnswer").textContent = m.answer ? `Vision model answer (${fmt(m.ms)}): ${m.answer}` : "Vision model gave no answer";
      break;
    case "turn_end":
      if (m.metrics) renderTurnMetrics(m.metrics);
      if (!state.sources.size) pill("assistant", "assistant idle");
      break;
    case "interrupt": {
      const t0 = performance.now();
      state.cancelled.add(m.turn_id);
      if (m.turn_id >= state.playTurn) stopPlayback();
      const tStop = performance.now();
      const stopMs = tStop - t0;
      $("mStop").textContent = fmt(stopMs);
      const e2eInt = m.onset_client_ms != null ? tStop - m.onset_client_ms : null;
      if (e2eInt != null) $("mIntE2E").textContent = fmt(e2eInt);
      send({ type: "playback_stopped", turn_id: m.turn_id, client_stop_ms: stopMs, rtt_ms: state.rtt,
             client_e2e_interrupt_ms: e2eInt });
      pill("interrupt", `interrupted turn ${m.turn_id}`, "alert");
      pill("assistant", "assistant idle");
      if (state.bubble) state.bubble.classList.add("cut");
      setTimeout(() => pill("interrupt", "no interruption"), 2500);
      break;
    }
    case "interrupt_metrics":
      $("mInt").textContent = `${fmt(m.detection_ms)} / ${fmt(m.generation_cancel_ms)} / ${fmt(m.server_total_ms)}`;
      break;
    case "video_stats":
      $("vCap").textContent = m.captured; $("vKept").textContent = m.kept;
      $("vDisc").textContent = m.discard_pct + "%"; $("vMs").textContent = fmt(m.avg_process_ms);
      break;
    case "playback_done": if (!state.sources.size) pill("assistant", "assistant idle"); break;
    case "reset_ok": logMsg("sys", "history cleared"); break;
    case "error": {
      const msg = m.message + (m.recoverable ? " (you can try again)" : "");
      logMsg("sys", "error: " + msg); showError(msg); pill("assistant", "assistant idle"); break;
    }
  }
}

function updateSpec() { $("mSpec").textContent = `${state.spec.released} / ${state.spec.discarded} · ${state.spec.merged}`; }

function renderProviders(m) {
  const sel = m.providers.selection || {};
  const rows = ["asr", "llm", "vlm", "tts"].map((k) => {
    const p = m.providers[k];
    let label = p ? p.label : (k === "vlm" ? (m.providers.vision_via === "llm"
      ? "none: the LLM looks at frames itself" : "none: visual understanding unavailable") : "unavailable");
    const st = sel[k] && sel[k].status;
    if (st && st !== "as requested") {  // never present a fallback as the requested provider
      label += ` <b class="fallback">(${st}; requested ${sel[k].requested})</b>`;
      (sel[k].reasons || []).forEach((r) => logMsg("sys", r));
    }
    return `<tr><td>${k.toUpperCase()}</td><td>${label}</td></tr>`;
  });
  rows.push(`<tr><td>VAD</td><td>${m.vad}</td></tr><tr><td>Device</td><td>${m.providers.device}</td></tr>`);
  $("providers").innerHTML = "<tbody>" + rows.join("") + "</tbody>";
  $("mockBanner").classList.toggle("hidden", !m.mock);
  const va = m.providers.vision_available;
  pill("vision", va ? "vision: available" : "vision: unavailable", va ? "on" : "warn");
  for (const n of m.providers.notes || []) if (/unavailable|MOCK|not pulled|not reachable|no vision/.test(n)) logMsg("sys", n);
}

function renderTurnMetrics(x) {
  $("mBreak").textContent = `${fmt(x.asr_ms)} / ${fmt(x.llm_ttft_ms)} / ${fmt(x.tts_first_byte_ms)}`;
  const prov = Object.entries(x.providers || {}).map(([k, v]) => `${k}: ${v}`).join(" · ");
  $("turnProviders").textContent = prov ? `This turn used: ${prov}` : "";
  if (x.fallback) showError("A mock FALLBACK produced part of this reply: it is not a real model answer.");
}

// ------------------------------------------------------------ session flow
// Why the camera could not start, in words a user can act on.
function cameraHint(e) {
  switch (e && e.name) {
    case "NotAllowedError": case "SecurityError":
      return "camera blocked: allow it for this site, and on macOS in System Settings > Privacy & Security > Camera for your browser";
    case "NotReadableError": case "AbortError":
      return "camera busy: another app (Zoom, FaceTime, Photo Booth...) is using it";
    case "NotFoundError": case "OverconstrainedError":
      return "no camera found";
    default: return "camera unavailable" + (e ? ` (${e.name})` : "");
  }
}

function setCamera(on, why) {
  $("camOff").textContent = on ? "" : (why || "camera off") + (state.stream ? " (click to retry)" : "");
  $("camOff").classList.toggle("hidden", on);
  state.cameraOn = on;
}

// Microphone and camera are requested separately: a camera problem never blocks the
// voice session, and its real cause is shown instead of a silent "camera off".
async function enableCamera() {
  if (!state.stream) return;
  try {
    const v = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    const track = v.getVideoTracks()[0];
    state.stream.getVideoTracks().forEach((t) => { state.stream.removeTrack(t); t.stop(); });
    state.stream.addTrack(track);
    track.onended = () => { setCamera(false, "camera stopped (unplugged or taken by another app)");
                            logMsg("sys", "camera stopped"); };
    $("preview").srcObject = state.stream;
    setCamera(true);
    if (!state.videoTimer) startVideo();
  } catch (e) {
    setCamera(false, cameraHint(e));
    logMsg("sys", cameraHint(e));
  }
}

$("camOff").addEventListener("click", () => { if (state.stream && !state.cameraOn) enableCamera(); });

async function start() {
  $("startBtn").disabled = true;
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
  } catch (e2) {
    logMsg("sys", "microphone unavailable: " + e2.name + " " + e2.message);
    $("startBtn").disabled = false; return;
  }
  connect();
  await startAudio();
  await enableCamera();
  ["stopBtn", "hushBtn", "resetBtn", "textInput", "sendBtn"].forEach((id) => ($(id).disabled = false));
}

function connect() {
  // one socket per page: never open a second one while the current one is alive
  if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) return;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  state.ws = ws;
  pill("conn", "connecting", "busy");
  ws.onopen = () => {
    state.reconnects = 0;
    pill("conn", "connected", "on");
    state.pingTimer = setInterval(() => send({ type: "ping", t: performance.now() }), 2000);
  };
  ws.onmessage = (e) => (typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : playChunk(e.data));
  ws.onclose = (ev) => {
    pill("conn", "disconnected"); clearInterval(state.pingTimer);
    pill("assistant", "assistant idle");
    if (state.ws !== ws) return; // an older socket
    if (state.stream) { // unexpected drop while session running: reconnect with backoff
      const delay = Math.min(10000, 1000 * 2 ** state.reconnects++);
      const why = ev.code === 1011 ? " (server keepalive timeout: the server was blocked or overloaded)" : "";
      logMsg("sys", `connection lost: code ${ev.code}${ev.reason ? " " + ev.reason : ""}${why}; reconnecting in ${delay / 1000}s...`);
      console.warn("websocket closed", ev.code, ev.reason);
      setTimeout(() => state.stream && connect(), delay);
    }
  };
  ws.onerror = () => pill("conn", "error", "alert");
}

function stop() {
  const s = state.stream; state.stream = null;
  clearInterval(state.videoTimer); clearInterval(state.pingTimer);
  if (state.ws) state.ws.close();
  stopPlayback();
  if (s) s.getTracks().forEach((t) => t.stop());
  if (state.ctx) state.ctx.close();
  state.videoTimer = null;
  $("preview").srcObject = null; setCamera(false, "camera off");
  $("startBtn").disabled = false;
  ["stopBtn", "hushBtn", "resetBtn", "textInput", "sendBtn"].forEach((id) => ($(id).disabled = true));
  pill("speech", "idle"); pill("assistant", "assistant idle");
}

$("startBtn").onclick = start;
$("stopBtn").onclick = stop;
$("hushBtn").onclick = () => send({ type: "interrupt" });
$("resetBtn").onclick = () => { send({ type: "reset" }); $("log").innerHTML = ""; };
$("textForm").onsubmit = (e) => {
  e.preventDefault();
  const t = $("textInput").value.trim();
  if (!t) return;
  if (state.ctx && state.ctx.state === "suspended") state.ctx.resume();
  send({ type: "text", text: t }); $("textInput").value = "";
};
