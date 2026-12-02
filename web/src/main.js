// VoiceGuard client: upload -> API -> verdict, segment waveform, score chart, segment list with playback.
// Everything shown comes from the real E7a model: on the phone (local.js, Android app) or from the API (website).
import { API_BASE, ApiError, analyse, health } from "./api.js";
import { analyseLocal, available as localAvailable, loadModel } from "./local.js";
import { drawChart, drawWave, peaks } from "./draw.js";
import { initNative } from "./native.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtT = (s) => { s = Math.max(0, s); const m = Math.floor(s / 60); return `${m}:${(s - 60 * m).toFixed(1).padStart(4, "0")}`; };
const pct = (p, d = 1) => `${(100 * p).toFixed(d)}%`;
const ALLOWED = [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"];
const LOCAL = localAvailable();      // Android app: the model runs on the phone, no server

const state = {
  limits: { max_upload_mb: 20, max_seconds: 180 },
  server: "checking",              // checking | online | waking | offline | error
  file: null, url: null, duration: null, peaks: null,
  busy: false, abort: null, result: null, stopAt: null,
};

/* ---------------- connection status / cold start ---------------- */
const CONN_TEXT = {
  checking: "Checking server…", online: "Server online", waking: "Waking server…", offline: "Server unreachable",
  error: "Server error", nourl: "No server configured", noconn: "You are offline",
  device: "On-device model", deviceload: "Preparing model…", deviceerr: "Model failed to load",
};
function setConn(s, detail) {
  state.server = s;
  const b = $("conn");
  b.dataset.state = s;
  b.querySelector(".txt").textContent = CONN_TEXT[s] || s;
  b.title = detail || "Connection to the analysis server. Tap to check again.";
  updateGo();
}

function banner(kind, html) {
  const el = $("banner");
  if (!kind) { el.hidden = true; el.innerHTML = ""; return; }
  el.className = `banner ${kind}`;
  el.innerHTML = html;
  el.hidden = false;
}

let pollTimer = null;
let wakeStarted = 0;
async function prepareDevice() {
  setConn("deviceload", "The model runs on this phone. The first start unpacks it (a few seconds).");
  showLimits();
  $("apiinfo").textContent = "On-device analysis · no audio leaves the phone";
  try {
    const r = await loadModel();
    setConn("device", `E7a on this phone (ONNX Runtime, ${r?.threads ?? "?"} threads). No audio leaves the device.`);
    banner(null);
  } catch (e) {
    setConn("deviceerr", String(e?.message || e));
    banner("err", `The on-device model could not be loaded: ${esc(e?.message || e)}. Restart the app; if it keeps
      failing, free some storage (the model needs about 130 MB).`);
  }
}

async function checkServer(manual = false) {
  clearTimeout(pollTimer);
  if (LOCAL) { if (manual || state.server !== "device") await prepareDevice(); return; }
  if (!API_BASE) { setConn("nourl"); banner("err", "This build has no API URL. Set <code>VITE_API_BASE_URL</code> and rebuild."); return; }
  if (!navigator.onLine) { setConn("noconn"); banner("err", "You are offline. Connect to the internet to analyse audio."); return; }
  if (manual || state.server === "offline") setConn("checking");
  try {
    const h = await health();
    if (h.limits) state.limits = h.limits;
    showLimits();
    if (h.status === "ok" && h.model_loaded) {
      setConn("online", `Model ${h.model} on ${h.device}${h.zero_gpu ? " (ZeroGPU)" : ""}`);
      wakeStarted = 0;
      banner(null);
      $("apiinfo").textContent = `API ${new URL(API_BASE).host}`;
      pollTimer = setTimeout(checkServer, 120_000);
      return;
    }
    if (h.status === "error") {
      setConn("error", h.error || "");
      banner("err", "The analysis server started but its model failed to load. The owner has to check the Space logs.");
      pollTimer = setTimeout(checkServer, 60_000);
      return;
    }
    throw new ApiError("unreachable", "loading");
  } catch (e) {
    if (e.kind === "offline") { setConn("noconn"); return; }
    // Free Spaces sleep after inactivity; the first request wakes them. Keep polling for up to 5 minutes.
    if (!wakeStarted) wakeStarted = Date.now();
    const waited = (Date.now() - wakeStarted) / 1000;
    if (waited < 300) {
      setConn("waking");
      banner("warn", `<b>Waking up the analysis server…</b> The free server sleeps when nobody uses it and takes
        about 1–3 minutes to start. You can pick a file meanwhile. <span class="mono">${Math.round(waited)} s</span>`);
      pollTimer = setTimeout(checkServer, 5_000);
    } else {
      setConn("offline");
      banner("err", `The analysis server isn't answering. It may be restarting or over its free limits.
        <button class="btn ghost sm" type="button" id="retry">Try again</button>`);
      $("retry")?.addEventListener("click", () => { wakeStarted = 0; checkServer(true); });
      pollTimer = setTimeout(checkServer, 60_000);
    }
  }
}

function showLimits() {
  const l = state.limits;
  $("limits").textContent = `WAV, MP3, M4A, FLAC, OGG or AAC · up to ${Math.round(l.max_upload_mb)} MB · up to ${Math.round(l.max_seconds / 60)} minutes`;
}

/* ---------------- file selection ---------------- */
function showError(msg) {
  const el = $("error");
  if (!msg) { el.hidden = true; el.textContent = ""; return; }
  el.innerHTML = msg;
  el.hidden = false;
}

async function pickFile(f) {
  showError(null);
  if (!f) return;
  const ext = (f.name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
  if (!ALLOWED.includes(ext)) { showError(`<b>${esc(f.name)}</b> isn't a supported type. Use WAV, MP3, M4A, FLAC, OGG or AAC.`); return; }
  if (f.size === 0) { showError("That file is empty."); return; }
  if (f.size > state.limits.max_upload_mb * 2 ** 20) {
    showError(`That file is ${(f.size / 2 ** 20).toFixed(1)} MB; the limit is ${Math.round(state.limits.max_upload_mb)} MB. Trim or compress it (for example to MP3) and try again.`);
    return;
  }
  clearResult();
  if (state.url) URL.revokeObjectURL(state.url);
  state.file = f;
  state.url = URL.createObjectURL(f);
  state.duration = null;
  state.peaks = null;
  $("fname").textContent = f.name;
  $("fmeta").innerHTML = `<span><b>${(f.size / 2 ** 20).toFixed(2)} MB</b></span><span>${esc(ext.slice(1).toUpperCase())}</span><span id="fdur">reading…</span>`;
  $("filecard").hidden = false;
  $("drop").classList.add("has");
  $("audio").src = state.url;
  updateGo();
  try {
    const buf = await f.arrayBuffer();
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    const audio = await ctx.decodeAudioData(buf);
    ctx.close?.();
    if (state.file !== f) return;
    state.duration = audio.duration;
    state.peaks = peaks(audio, 1600);
    $("fdur").textContent = fmtT(audio.duration);
    if (audio.duration > state.limits.max_seconds) {
      showError(`This recording is ${Math.round(audio.duration)} s long; the limit is ${Math.round(state.limits.max_seconds)} s. Trim it and try again.`);
      state.file = null;
    }
  } catch {
    // The browser can't decode it locally (some AAC/OGG variants); the server decodes with FFmpeg anyway.
    if (state.file === f) $("fdur").textContent = "length shown after analysis";
  }
  updateGo();
}

function clearFile() {
  if (state.busy) return;
  state.file = null;
  $("file").value = "";
  $("filecard").hidden = true;
  $("drop").classList.remove("has");
  showError(null);
  clearResult();
  updateGo();
}

function updateGo() {
  const ready = !!state.file && !state.busy && ["online", "waking", "checking", "offline", "device", "deviceload"].includes(state.server);
  $("go").disabled = !ready;
  $("go").textContent = state.server === "waking" ? "Analyse (server is waking up)" : "Analyse recording";
}

/* ---------------- analysis ---------------- */
const STAGE = {
  upload: ["Uploading…", "Sending the file to the analysis server."],
  queue: ["Waiting for the server…", "Queued for a GPU. A sleeping server needs 1–3 minutes to wake up."],
  analyse: ["Analysing…", "WavLM + CNN-BiLSTM is scoring the recording and labelling each 0.16 s."],
};
// on-device stages, shown in the same three step slots
const LOCAL_STAGE = {
  decode: ["upload", "Reading the audio…", "Decoding and resampling to 16 kHz on this phone."],
  load: ["queue", "Preparing the model…", "Opening WavLM + CNN-BiLSTM on this phone."],
  analyse: ["analyse", "Analysing on this phone…", ""],
};
function setStage(k, detail) {
  if (LOCAL && LOCAL_STAGE[k]) {
    const [slot, t, s] = LOCAL_STAGE[k];
    $("ptitle").textContent = t;
    $("psub").textContent = k === "analyse" && detail
      ? `${detail.what === "segments" ? "Labelling every 0.16 s (segment model)" : "Scoring the verdict (4-s windows)"}: step ${Math.min(detail.done + 1, detail.total)} of ${detail.total}.` : s;
    return markStep(slot);
  }
  const [t, s] = STAGE[k] || ["Working…", ""];
  $("ptitle").textContent = t;
  $("psub").textContent = s;
  markStep(k);
}
function markStep(k) {
  const order = ["upload", "queue", "analyse", "done"];
  const i = order.indexOf(k);
  for (const li of $("steps").children) {
    const j = order.indexOf(li.dataset.k);
    li.className = j < i ? "done" : j === i ? "now" : "";
  }
}

async function run() {
  if (!state.file || state.busy) return;
  state.busy = true;
  state.abort = new AbortController();
  showError(null);
  clearResult();
  $("progress").hidden = false;
  $("cancel").hidden = false;
  updateGo();
  const t0 = performance.now();
  const tick = setInterval(() => { $("psub").dataset.t = `${Math.round((performance.now() - t0) / 1000)} s`; }, 500);
  try {
    let res;
    if (LOCAL) {
      res = await analyseLocal(state.file, setStage, state.abort.signal);
    } else {
      if (state.server !== "online") {
        setStage("queue");
        await waitOnline(state.abort.signal);
      }
      res = await analyse(state.file, setStage, state.abort.signal);
    }
    res._roundtrip = (performance.now() - t0) / 1000;
    state.result = res;
    render(res);
  } catch (e) {
    const kind = e instanceof ApiError || e?.kind ? e.kind : LOCAL ? "device" : "server";
    const msg = {
      device: `This phone couldn't analyse the file: ${esc(e?.message || e)}. If it's an unusual format, convert it to WAV or MP3 and try again.`,
      cancelled: null,
      offline: "You are offline. Connect to the internet and try again.",
      unreachable: "Can't reach the analysis server. It may still be waking up; wait a minute and try again.",
      timeout: "The server took too long. A sleeping server can need a few minutes on the first request; try again, or use a shorter clip.",
      quota: esc(e.message) + " Free GPU time is shared per visitor per day; try again later.",
      rejected: esc(e.message),
      server: esc(e.message || "The server had a problem. Try again in a moment."),
    }[kind];
    if (msg) showError(`<b>Analysis failed.</b> ${msg}`);
    if (!LOCAL && (kind === "unreachable" || kind === "timeout")) checkServer();
  } finally {
    clearInterval(tick);
    state.busy = false;
    state.abort = null;
    $("progress").hidden = true;
    $("cancel").hidden = true;
    updateGo();
  }
}

function waitOnline(signal) {
  return new Promise((resolve, reject) => {
    const t0 = Date.now();
    const loop = async () => {
      if (signal.aborted) return reject(new ApiError("cancelled", "Cancelled."));
      if (state.server === "online") return resolve();
      if (Date.now() - t0 > 300_000) return reject(new ApiError("unreachable", "Server did not wake up."));
      if (state.server !== "waking" && state.server !== "checking") await checkServer(true);
      setTimeout(loop, 2_000);
    };
    loop();
  });
}

/* ---------------- result rendering ---------------- */
function clearResult() {
  state.result = null;
  $("result").hidden = true;
  stopAudio();
}

function ring(p, color) {
  const r = 52, c = 2 * Math.PI * r;
  return `<div class="ring" style="--c:${color}"><svg width="128" height="128" viewBox="0 0 128 128" aria-hidden="true">
    <circle cx="64" cy="64" r="${r}" stroke="var(--line)" stroke-width="10" fill="none"/>
    <circle class="arc" cx="64" cy="64" r="${r}" stroke="${color}" stroke-width="10" fill="none" stroke-linecap="round"
      stroke-dasharray="${c}" stroke-dashoffset="${c * (1 - p)}" style="--circ:${c}"/></svg>
    <div class="lbl"><b>${(100 * p).toFixed(1)}%</b><span>confidence</span></div></div>`;
}

const TRUST_COLOR = { "very low": "var(--syn)", low: "var(--syn)", medium: "var(--amber)", high: "var(--real)", "very high": "var(--real)" };

function render(r) {
  const fake = r.verdict === "Fake";
  const col = fake ? "var(--syn)" : "var(--real)";
  const word = fake ? "SYNTHETIC" : "REAL";
  const t = r.temporal || {};
  const elapsed = r.elapsed_s != null ? `${r.elapsed_s.toFixed(1)} s` : `${r._roundtrip.toFixed(1)} s`;
  const facts = [
    ["Model", esc(r.model_label)],
    ["Confidence", pct(r.confidence)],
    ["Held-out trust", r.trust ? `<span class="chip" style="color:${TRUST_COLOR[r.trust.level]}">${esc(r.trust.level)}</span>` : "–"],
    ["Analysis time", elapsed],
    ["Duration", fmtT(r.duration_s)],
  ];
  $("verdict").innerHTML = `<div class="verdict" style="--c:${col};--tint:${fake ? "rgba(248,113,113,.10)" : "rgba(52,211,153,.09)"}">
    ${ring(r.confidence, col)}
    <div class="vmain"><div class="k">Final verdict · ${esc(r.file)}</div>
      <div class="w">${word}</div>
      <div class="d">${fake ? "Likely synthetic or voice-converted speech." : "Likely genuine (bona fide) speech."}
        Synthetic probability <b>${pct(r.p_fake)}</b>, real probability <b>${pct(r.p_real)}</b>; classified SYNTHETIC at 50% or more.</div>
      <div class="meter"><div class="lab"><span style="color:var(--real)">REAL <b>${pct(r.p_real)}</b></span><span style="color:var(--syn)">SYNTHETIC <b>${pct(r.p_fake)}</b></span></div>
        <div class="track" role="img" aria-label="Real ${pct(r.p_real)}, synthetic ${pct(r.p_fake)}"><div class="r" style="width:${100 * r.p_real}%"></div><div class="f" style="width:${100 * r.p_fake}%"></div><div class="mid"></div></div></div>
    </div>
    <div class="facts">${facts.map(([k, v]) => `<div><div class="fk">${k}</div><div class="fv">${v}</div></div>`).join("")}</div>
  </div>`;

  const ood = $("ood");
  if (r.out_of_distribution) {
    ood.innerHTML = `<b>This may not be ordinary speech.</b> ${esc((r.ood_reasons || []).join("; "))}. The verdict is less reliable.`;
    ood.hidden = false;
  } else ood.hidden = true;

  // segment summary
  const ps = t.pct_of_speech || {};
  const cnt = t.counts || {};
  $("segsum").innerHTML = t.regions
    ? `<span class="chip real">REAL ${Math.round(ps.REAL || 0)}% of speech</span> <span class="chip syn">FAKE ${Math.round(ps.FAKE || 0)}% · ${cnt.FAKE || 0} region(s)</span>`
    : `<span class="chip mute">${r.on_device ? "speech fits in one 4-s window: no timeline" : "segment model unavailable"}</span>`;

  // segment table: speech regions from the T1 model
  const regs = (t.regions || []).filter((g) => g.label !== "NO SPEECH");
  $("segtbl").querySelector("tbody").innerHTML = regs.length ? regs.map((g, i) => `<tr data-a="${g.start_s}" data-b="${g.end_s}">
      <td class="mono">${i + 1}</td>
      <td><span class="chip ${g.label === "FAKE" ? "syn" : "real"}">${g.label}</span></td>
      <td class="mono">${fmtT(g.start_s)}</td><td class="mono">${fmtT(g.end_s)}</td>
      <td><div class="cbar"><div style="width:${100 * g.confidence}%;background:${g.label === "FAKE" ? "var(--syn)" : "var(--real)"}"></div></div><span class="mono">${pct(g.confidence, 0)}</span></td>
      <td><button class="btn ghost xs seg-play" type="button" aria-label="Play ${fmtT(g.start_s)} to ${fmtT(g.end_s)}">▶</button></td></tr>`).join("")
    : `<tr><td colspan="6" class="mute">${r.on_device ? "The speech fits in one 4-s window, so there is one score for the whole clip." : "No speech found by the segment model."}</td></tr>`;

  // trust panel
  const tr = r.trust;
  $("trust").innerHTML = tr ? `<div class="panel trust"><div class="ph">How far to trust it <span class="chip" style="color:${TRUST_COLOR[tr.level]}">${esc(tr.level)} confidence</span></div>
      <p>${esc(tr.advice)}</p>
      ${Object.entries(tr.heldout_accuracy_pct || {}).map(([k, v]) => `<div class="hbar"><div class="l"><span>${esc(k)}</span><b>${v.toFixed(0)}% right</b></div>
        <div class="t"><div style="width:${v}%;background:${v >= 90 ? "var(--real)" : v >= 70 ? "var(--amber)" : "var(--syn)"}"></div></div></div>`).join("")}
      <p class="small">How often verdicts with this confidence were right on held-out test sets.</p></div>` : "";

  // flagged regions (E7a local timeline) with evidence
  const segs = r.segments || [];
  $("flagged").innerHTML = segs.length ? segs.map((s, i) => `<details class="panel flag" ${i === 0 ? "open" : ""}>
      <summary><span class="chip syn">S${i + 1}</span> <span class="mono">${fmtT(s.start_s)}–${fmtT(s.end_s)}</span> · ${s.duration_s.toFixed(1)} s · ${pct(s.p_fake, 0)} synthetic · ${esc(s.severity)} severity
        <button class="btn ghost xs seg-play" type="button" data-a="${s.start_s}" data-b="${s.end_s}">▶ Listen</button></summary>
      <div class="ev"><div><h4>Model evidence</h4><ul>${(s.model_evidence || ["n/a"]).map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div>
        <div><h4>Acoustic measurements</h4><ul>${(s.acoustic_evidence?.length ? s.acoustic_evidence : ["No measured property stands out for this segment."]).map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div></div>
    </details>`).join("")
    : `<div class="note">${fake ? "No single region crosses 50% locally: the SYNTHETIC verdict comes from evidence spread over the whole file." : "No part of the recording reaches 50% in the local analysis."}</div>`;

  if (r.on_device && r.temporal?.source !== "t1") $("segdesc").textContent = "Each 1-s step labelled REAL or FAKE from the verdict model's 4-s windows, computed on this phone. Tap the waveform or a row to listen.";
  $("expl").innerHTML = (r.explanation || ["No explanation returned."]).map((x) => `<li>${esc(x)}</li>`).join("");
  if (state.duration == null) { state.duration = r.duration_s; $("fdur") && ($("fdur").textContent = fmtT(r.duration_s)); }
  $("result").hidden = false;
  $("play").disabled = false;
  redraw();
  $("result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

function redraw() {
  const r = state.result;
  if (!r) return;
  drawWave($("wave"), state.peaks, r.temporal?.frames || [], r.duration_s, $("waxis"));
  drawChart($("chart"), r.timeline || [], r.segments || [], r.duration_s);
}

/* ---------------- playback ---------------- */
const audio = () => $("audio");
function stopAudio() {
  const a = audio();
  if (!a) return;
  a.pause();
  state.stopAt = null;
  $("play").textContent = "▶ Play";
  $("playhead").hidden = true;
}
function playRange(a, b) {
  const el = audio();
  el.currentTime = a;
  state.stopAt = b ?? null;
  el.play().then(() => { $("play").textContent = "❚❚ Pause"; }).catch(() => showError("This device can't play the file. The analysis is still valid."));
}
function onTime() {
  const el = audio();
  const r = state.result;
  $("ptime").textContent = fmtT(el.currentTime);
  if (r) {
    const ph = $("playhead");
    ph.hidden = false;
    ph.style.left = `${(100 * el.currentTime) / Math.max(r.duration_s, 0.01)}%`;
  }
  if (state.stopAt != null && el.currentTime >= state.stopAt) stopAudio();
}

/* ---------------- wiring ---------------- */
function wire() {
  $("file").addEventListener("change", (e) => pickFile(e.target.files?.[0]));
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => pickFile(e.dataTransfer?.files?.[0]));
  $("clear").addEventListener("click", clearFile);
  $("go").addEventListener("click", run);
  $("cancel").addEventListener("click", () => state.abort?.abort());
  $("conn").addEventListener("click", () => { wakeStarted = 0; checkServer(true); });
  $("play").addEventListener("click", () => (audio().paused ? playRange(audio().currentTime >= (state.result?.duration_s || 0) - 0.05 ? 0 : audio().currentTime) : stopAudio()));
  audio().addEventListener("timeupdate", onTime);
  audio().addEventListener("ended", stopAudio);
  $("wave").addEventListener("click", (e) => {
    const r = state.result;
    if (!r) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const t = ((e.clientX - rect.left) / rect.width) * r.duration_s;
    const f = (r.temporal?.regions || []).find((g) => t >= g.start_s && t < g.end_s);
    playRange(f ? f.start_s : t, f ? f.end_s : null);
  });
  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-play");
    if (!btn) return;
    e.preventDefault();
    const row = btn.closest("[data-a]");
    const src = btn.dataset.a != null ? btn : row;
    playRange(+src.dataset.a, +src.dataset.b);
  });
  $("segtbl").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-a]");
    if (tr && !e.target.closest("button")) playRange(+tr.dataset.a, +tr.dataset.b);
  });
  let rz;
  addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(redraw, 120); });
  addEventListener("online", () => checkServer(true));
  addEventListener("offline", () => setConn("noconn"));
  if (matchMedia("(hover: none)").matches) document.documentElement.classList.add("touch");
}

document.documentElement.classList.remove("no-js");
wire();
initNative();
if (LOCAL) document.querySelector(".foot span").textContent = "VoiceGuard · WavLM-Base+ + CNN-BiLSTM-Att (E7a) with a 0.16-s segment model, running on this phone";
checkServer();
