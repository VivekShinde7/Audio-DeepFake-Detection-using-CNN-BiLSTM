// Canvas drawing: the waveform coloured by the segment model's 0.16-s labels, and the synthetic-score chart.
const C = { real: "#34d399", syn: "#f87171", grey: "#64748b", cyan: "#22d3ee", line: "#1f2a3c", mute: "#8b98ad", dim: "#5d6b82" };

/** Min/max peaks of the first channel, `n` columns. */
export function peaks(audioBuffer, n) {
  const ch = audioBuffer.getChannelData(0);
  const step = Math.max(1, Math.floor(ch.length / n));
  const out = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) {
    let lo = 1, hi = -1;
    const s = i * step, e = Math.min(ch.length, s + step);
    for (let j = s; j < e; j++) { const v = ch[j]; if (v < lo) lo = v; if (v > hi) hi = v; }
    out[2 * i] = lo === 1 ? 0 : lo;
    out[2 * i + 1] = hi === -1 ? 0 : hi;
  }
  return out;
}

function setup(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const w = canvas.clientWidth || canvas.parentElement.clientWidth;
  const h = canvas.clientHeight || +canvas.getAttribute("height");
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

const labelColor = (f) => (f.label === "FAKE" ? C.syn : f.label === "REAL" ? C.real : C.grey);

function ticks(dur, n) {
  const raw = dur / n;
  const mag = 10 ** Math.floor(Math.log10(Math.max(raw, 1e-3)));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const out = [];
  for (let t = 0; t <= dur + 1e-9; t += step) out.push(+t.toFixed(3));
  return out;
}

/** Waveform with each 0.16-s frame tinted REAL (green) / FAKE (red) / NO SPEECH (grey); strip of labels underneath. */
export function drawWave(canvas, pk, frames, dur, axisEl) {
  const { ctx, w, h } = setup(canvas);
  const strip = 14, gap = 6, wh = h - strip - gap, mid = wh / 2;
  const x = (t) => (t / Math.max(dur, 1e-3)) * w;
  for (const f of frames) {                       // faint background bands
    ctx.fillStyle = labelColor(f) + (f.label === "NO SPEECH" ? "10" : "1f");
    ctx.fillRect(x(f.start_s), 0, Math.max(1, x(f.end_s) - x(f.start_s)), wh);
  }
  ctx.fillStyle = C.line;
  ctx.fillRect(0, mid, w, 1);
  if (pk) {
    const n = pk.length / 2;
    const fi = (t) => frames.find((f) => t >= f.start_s && t < f.end_s);
    for (let px = 0; px < w; px++) {
      const i = Math.min(n - 1, Math.floor((px / w) * n));
      const lo = pk[2 * i], hi = pk[2 * i + 1];
      const f = fi((px / w) * dur);
      ctx.fillStyle = f ? labelColor(f) : C.cyan;
      const y0 = mid - hi * mid * 0.95, y1 = mid - lo * mid * 0.95;
      ctx.fillRect(px, y0, 1, Math.max(1, y1 - y0));
    }
  } else {
    ctx.fillStyle = C.dim;
    ctx.font = "12px Inter, system-ui, sans-serif";
    ctx.fillText("Waveform preview not available for this format on this device; labels are below.", 10, mid - 8);
  }
  for (const f of frames) {                       // label strip
    ctx.fillStyle = labelColor(f);
    ctx.fillRect(x(f.start_s), wh + gap, Math.max(1, x(f.end_s) - x(f.start_s)), strip);
  }
  if (axisEl) {
    axisEl.innerHTML = ticks(dur, w < 480 ? 4 : 8)
      .map((t) => `<span style="left:${(100 * t) / Math.max(dur, 1e-3)}%">${t < 60 ? t.toFixed(t % 1 ? 1 : 0) + " s" : `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, "0")}`}</span>`)
      .join("");
  }
}

/** Synthetic probability (%) per timeline step, REAL / SYNTHETIC zones, 50% threshold, flagged segments shaded. */
export function drawChart(canvas, timeline, segments, dur) {
  const { ctx, w, h } = setup(canvas);
  const L = 40, R = 10, T = 10, B = 26;
  const pw = w - L - R, ph = h - T - B;
  const x = (t) => L + (t / Math.max(dur, 1e-3)) * pw;
  const y = (p) => T + (1 - p) * ph;
  ctx.fillStyle = "rgba(248,113,113,.08)"; ctx.fillRect(L, y(1), pw, y(0.5) - y(1));
  ctx.fillStyle = "rgba(52,211,153,.07)"; ctx.fillRect(L, y(0.5), pw, y(0) - y(0.5));
  for (const s of segments) {
    ctx.fillStyle = "rgba(248,113,113,.14)";
    ctx.fillRect(x(s.start_s), T, x(s.end_s) - x(s.start_s), ph);
  }
  ctx.font = "11px Inter, system-ui, sans-serif";
  ctx.fillStyle = C.mute;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.fillText(`${v * 100}%`, L - 6, y(v));
    ctx.fillStyle = C.line; ctx.fillRect(L, Math.round(y(v)), pw, 1); ctx.fillStyle = C.mute;
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const t of ticks(dur, w < 480 ? 4 : 8)) ctx.fillText(`${t}s`, x(t), T + ph + 7);
  ctx.setLineDash([6, 4]); ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.3;
  ctx.beginPath(); ctx.moveTo(L, y(0.5)); ctx.lineTo(L + pw, y(0.5)); ctx.stroke(); ctx.setLineDash([]);
  ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.font = "600 11px Inter, system-ui, sans-serif";
  ctx.fillStyle = C.syn; ctx.fillText("SYNTHETIC", L + 6, y(1) + 4);
  ctx.fillStyle = C.real; ctx.fillText("REAL", L + 6, y(0.5) + 4);
  ctx.strokeStyle = C.cyan; ctx.lineWidth = 2.4; ctx.lineJoin = "round";
  let open = false;
  ctx.beginPath();
  for (const s of timeline) {
    if (s.p_fake == null) { open = false; continue; }
    const px = x((s.start_s + s.end_s) / 2), py = y(s.p_fake);
    if (!open) { ctx.moveTo(px, py); open = true; } else ctx.lineTo(px, py);
  }
  ctx.stroke();
  for (const s of timeline) {
    if (s.p_fake == null) continue;
    ctx.fillStyle = s.p_fake > 0.5 ? C.syn : C.real;
    ctx.beginPath(); ctx.arc(x((s.start_s + s.end_s) / 2), y(s.p_fake), timeline.length > 80 ? 2 : 3.2, 0, 2 * Math.PI); ctx.fill();
  }
}
