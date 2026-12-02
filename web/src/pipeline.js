// The E7a pipeline steps that need no device APIs (shared by local.js and the Node test, scripts/test-pipeline.mjs).
// Constants come from e7a.meta.json, written by scripts/deploy/export_onnx.py from the run's reliability.json.
import META from "./e7a.meta.json" with { type: "json" };

export const SR = META.sample_rate, CROP = META.crop, HOP = META.hop;
const { a: CAL_A, b: CAL_B } = META.calibration;

export function speechBounds(x, topDb = META.trim_top_db, frame = META.trim_frame, hop = META.trim_hop) {
  const n = x.length;
  if (n < frame) return [0, n];
  const nf = 1 + Math.floor((n - frame) / hop);
  const rms = new Float64Array(nf);
  let mx = 0;
  for (let i = 0; i < nf; i++) {
    let s = 0;
    for (let j = i * hop, e = j + frame; j < e; j++) s += x[j] * x[j];
    rms[i] = Math.sqrt(s / frame + 1e-12);
    if (rms[i] > mx) mx = rms[i];
  }
  let first = -1, last = -1;
  for (let i = 0; i < nf; i++) {
    if (20 * Math.log10(rms[i] / (mx + 1e-12) + 1e-12) > -topDb) { if (first < 0) first = i; last = i; }
  }
  if (first < 0) return [0, n];
  return [first * hop, Math.min(n, last * hop + frame)];
}

export function windows(x) {
  const [s, e] = speechBounds(x);
  if (e - s <= CROP) return { region: [s, e], spans: [[s, e]] };
  const starts = [];
  for (let a = s; a <= e - CROP; a += HOP) starts.push(a);
  if (starts[starts.length - 1] + CROP < e) starts.push(e - CROP);
  return { region: [s, e], spans: starts.map((a) => [a, a + CROP]) };
}

export function fit(seg) {
  const out = new Float32Array(CROP);
  if (seg.length === 0) return out;
  for (let i = 0; i < CROP; i++) out[i] = seg[i % seg.length];
  return out;
}

export function toBase64(f32) {
  const u8 = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let s = "";
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}

/** Speech-energy test of adfd.timeline.speech_windows: >= 20% of 20-ms frames within 40 dB of the loudest, above -70 dBFS. */
function speechMask(x, spans) {
  const f = Math.round(0.02 * SR);
  const n = Math.max(1, Math.floor(x.length / f));
  const db = new Float64Array(n);
  let mx = -Infinity;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = i * f; j < (i + 1) * f && j < x.length; j++) s += x[j] * x[j];
    db[i] = 10 * Math.log10(s / f + 1e-12);
    if (db[i] > mx) mx = db[i];
  }
  return spans.map(([a, b]) => {
    const i0 = Math.floor(a / f), i1 = Math.max(i0 + 1, Math.floor(b / f));
    let act = 0, tot = 0;
    for (let i = i0; i < i1 && i < n; i++) { tot++; if (db[i] > mx - 40 && db[i] > -70) act++; }
    return tot > 0 && act / tot >= 0.2;
  });
}

const sig = (z) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, z))));
const severity = (p) => (p >= 0.85 ? "High" : p >= 0.7 ? "Medium" : "Low");

function trustFor(p) {
  const d = Math.abs(p - 0.5);
  const band = [0.1, 0.2, 0.3, 0.4].findIndex((b) => d < b);
  return META.trust[band < 0 ? 4 : band];
}

/* ---------------- T1 segment model: a label every 0.16 s (adfd.temporal) ---------------- */
const T = META.t1;
const T_WIN = T.win_frames, T_HOP = T.hop_frames, F_HOP = T.frame_hop, T_SAMPLES = T_WIN * F_HOP + T.extra;

function t1Starts(n) {
  if (n <= T_WIN) return [0];
  const s = [];
  for (let a = 0; a <= n - T_WIN; a += T_HOP) s.push(a);
  if (s[s.length - 1] !== n - T_WIN) s.push(n - T_WIN);
  return s;
}

/** Windows for T1: the audio padded to the 0.16-s grid (short clips repeated, as in training). */
export function t1Plan(x) {
  const nFrames = Math.max(1, Math.ceil(x.length / F_HOP));
  const span = Math.max(nFrames, T_WIN);
  let xx = new Float32Array(span * F_HOP + T.extra);
  xx.set(x.subarray(0, xx.length));
  if (nFrames < T_WIN && x.length > 0) {
    const core = xx.slice(0, nFrames * F_HOP);
    const rep = new Float32Array(T_WIN * F_HOP + T.extra);
    for (let i = 0; i < T_WIN * F_HOP; i++) rep[i] = core[i % core.length];
    xx = rep;
  }
  const starts = t1Starts(span);
  return { nFrames, span, starts, input: (i) => xx.slice(starts[i] * F_HOP, starts[i] * F_HOP + T_SAMPLES) };
}

/** Overlapping window frame logits -> one logit per frame (centre-weighted mean, short clips: mean of repeats). */
export function t1Combine(plan, rows) {
  const acc = new Float64Array(plan.span), ws = new Float64Array(plan.span);
  const w = Array.from({ length: T_WIN }, (_, i) => 1 - 0.75 * Math.abs(i - (T_WIN - 1) / 2) / ((T_WIN - 1) / 2));
  plan.starts.forEach((s, j) => {
    const row = rows[j];
    for (let k = 0; k < Math.min(row.length, T_WIN); k++) { acc[s + k] += row[k] * w[k]; ws[s + k] += w[k]; }
  });
  const z = Array.from(acc, (v, i) => v / Math.max(ws[i], 1e-9));
  if (plan.nFrames < T_WIN) {
    return Array.from({ length: plan.nFrames }, (_, k) => {
      let s = 0, m = 0;
      for (let i = k; i < T_WIN; i += plan.nFrames) { s += z[i]; m++; }
      return s / m;
    });
  }
  return z.slice(0, plan.nFrames);
}

function speechFrames(x, n) {
  const f = 320, m = Math.max(1, Math.floor(x.length / f));
  const db = new Float64Array(m);
  let mx = -Infinity;
  for (let i = 0; i < m; i++) {
    let s = 0;
    for (let j = i * f; j < (i + 1) * f; j++) { const v = j < x.length ? x[j] : 0; s += v * v; }
    db[i] = 10 * Math.log10(s / f + 1e-12);
    if (db[i] > mx) mx = db[i];
  }
  const per = F_HOP / f;
  return Array.from({ length: n }, (_, k) => {
    let a = 0, t = 0;
    for (let i = k * per; i < (k + 1) * per && i < m; i++) { t++; if (db[i] > mx - 40 && db[i] > -70) a++; }
    return t > 0 && a / t >= T.speech_min_frac;
  });
}

const r3 = (v) => Math.round(v * 1000) / 1000;

/** Frame logits -> the temporal block of the /predict body (frames, regions, % of speech, counts). */
export function t1Temporal(x, z) {
  const dur = x.length / SR, n = z.length;
  const p = z.map((v) => sig(T.calibration.a * v + T.calibration.b));
  const speech = speechFrames(x, n);
  const labs = p.map((q, k) => (!speech[k] ? "NO SPEECH" : q > 1 - q ? "FAKE" : "REAL"));
  const frames = p.map((q, k) => ({ start_s: r3(k * T.frame_s), end_s: r3(Math.min((k + 1) * T.frame_s, dur)),
    p_fake: q, p_real: 1 - q, speech: speech[k], label: labs[k] }));
  const regions = [];
  labs.forEach((lab, k) => {
    const last = regions[regions.length - 1];
    if (last && last.label === lab) last.ks.push(k); else regions.push({ label: lab, ks: [k] });
  });
  const regs = regions.map(({ label, ks }) => {
    const silent = label === "NO SPEECH";
    const q = ks.reduce((s, k) => s + p[k], 0) / ks.length;
    return { label, start_s: r3(ks[0] * T.frame_s), end_s: r3(Math.min((ks[ks.length - 1] + 1) * T.frame_s, dur)),
      p_fake: silent ? null : q, p_real: silent ? null : 1 - q, confidence: silent ? null : label === "FAKE" ? q : 1 - q,
      n_frames: ks.length };
  }).filter((r) => r.end_s > r.start_s);
  const secs = { REAL: 0, FAKE: 0, "NO SPEECH": 0 };
  for (const r of regs) secs[r.label] += r.end_s - r.start_s;
  const sp = secs.REAL + secs.FAKE;
  return {
    source: "t1", model: T.model, frame_s: T.frame_s, duration_s: dur, calibrated: true,
    decision: "argmax: FAKE if P(fake) > P(real), else REAL; silent frames NO SPEECH",
    frames, regions: regs, seconds: secs, analysed_s: sp,
    pct_of_speech: { REAL: sp ? (100 * secs.REAL) / sp : 0, FAKE: sp ? (100 * secs.FAKE) / sp : 0 },
    counts: Object.fromEntries(["REAL", "FAKE", "NO SPEECH"].map((k) => [k, regs.filter((r) => r.label === k).length])),
  };
}

/** Verdict, timeline, regions, segments, trust and explanation from the window logits (the /predict shape). */
export function summarise({ x, region, spans, logits, fileName, elapsed, t1 = null }) {
  const dur = x.length / SR;
  const z = logits.reduce((s, v) => s + v, 0) / logits.length;
  const p = sig(CAL_A * z + CAL_B);
  const fake = p >= META.decision_p;

  // timeline: 1-s steps, mean calibrated log-odds of the speech windows covering each step centre
  const step = 1.0;
  const speech = speechMask(x, spans);
  const zl = logits.map((l) => CAL_A * l + CAL_B);
  const k = Math.max(1, Math.ceil(dur / step - 1e-9));
  const timeline = [];
  for (let i = 0; i < k; i++) {
    const t = i * step, c = Math.min(t + step / 2, dur - 1e-6);
    let s = 0, m = 0;
    spans.forEach(([a, b], j) => { if (speech[j] && a / SR <= c && b / SR > c) { s += zl[j]; m++; } });
    timeline.push({ start_s: t, end_s: Math.min(t + step, dur), p_fake: m ? sig(s / m) : null });
  }
  const resolved = timeline.filter((w) => w.p_fake != null).length > 1 && spans.length > 1;

  // regions: consecutive steps FAKE (p > 0.5) / REAL / NO SPEECH
  const regions = [];
  for (const w of timeline) {
    const lab = w.p_fake == null ? "NO SPEECH" : w.p_fake > 0.5 ? "FAKE" : "REAL";
    const last = regions[regions.length - 1];
    if (last && last.label === lab) { last.end_s = w.end_s; if (w.p_fake != null) last.ps.push(w.p_fake); }
    else regions.push({ label: lab, start_s: w.start_s, end_s: w.end_s, ps: w.p_fake != null ? [w.p_fake] : [] });
  }
  for (const g of regions) {
    // mean in log-odds, as the PC app's segment blocks
    const zz = g.ps.map((q) => Math.log(Math.max(1e-6, q) / Math.max(1e-6, 1 - q)));
    g.p_fake = zz.length ? sig(zz.reduce((s, v) => s + v, 0) / zz.length) : null;
    g.peak = g.ps.length ? Math.max(...g.ps) : null;
    g.confidence = g.p_fake == null ? null : Math.max(g.p_fake, 1 - g.p_fake);
    delete g.ps;
  }
  const secs = { REAL: 0, FAKE: 0, "NO SPEECH": 0 };
  for (const g of regions) secs[g.label] += g.end_s - g.start_s;
  const sp = secs.REAL + secs.FAKE;
  const segments = resolved ? regions.filter((g) => g.label === "FAKE").map((g) => ({
    start_s: g.start_s, end_s: g.end_s, duration_s: g.end_s - g.start_s, p_fake: g.p_fake, p_fake_peak: g.peak,
    severity: severity(g.p_fake),
    model_evidence: [`Mean synthetic probability ${(100 * g.p_fake).toFixed(0)}% (peak ${(100 * g.peak).toFixed(0)}%) over the 4-s windows covering this part.`],
    acoustic_evidence: null,
  })) : [];

  const tr = trustFor(p);
  const r0 = region[0] / SR, r1 = region[1] / SR;
  return {
    file: fileName, model: META.model, model_label: META.label, on_device: true,
    verdict: fake ? "Fake" : "Real", p_fake: p, p_real: 1 - p, confidence: Math.max(p, 1 - p), calibrated: true,
    out_of_distribution: false, ood_reasons: [], duration_s: dur, elapsed_s: elapsed,
    timeline, segments, time_resolved: resolved,
    temporal: t1 || (resolved ? {
      source: "e7a-windows", frames: regions, regions,
      pct_of_speech: { REAL: sp ? (100 * secs.REAL) / sp : 0, FAKE: sp ? (100 * secs.FAKE) / sp : 0 },
      counts: { REAL: regions.filter((g) => g.label === "REAL").length, FAKE: regions.filter((g) => g.label === "FAKE").length },
    } : null),
    trust: { level: tr.level, advice: tr.advice, heldout_accuracy_pct: tr.heldout_accuracy_pct },
    explanation: [
      `Analysed on this phone with ${META.label}; no audio left the device.`,
      `Speech region ${r0.toFixed(1)}–${r1.toFixed(1)} s of ${dur.toFixed(1)} s, scored in ${spans.length} window(s) of 4 s (hop 1 s${spans.length === 1 && r1 - r0 < 4 ? ", repeat-padded" : ""}).`,
      `Mean window logit ${z.toFixed(2)} → calibrated synthetic probability ${(100 * p).toFixed(1)}%; SYNTHETIC at 50% or more.`,
      t1 ? `Segment model (T1): every 0.16 s labelled REAL or FAKE (${t1.frames.length} frames, ${(t1.pct_of_speech.FAKE).toFixed(0)}% of speech FAKE). It never changes the verdict.`
        : resolved ? "The timeline and segments are display only: each 1-s step averages the windows that cover it. They never change the verdict."
        : "The speech fits in one 4-s window, so the model gives one score for the whole clip and cannot say which part is real or fake.",
      ...(t1 && resolved ? ["The score chart and flagged regions come from the verdict model's 4-s windows (1-s steps)."] : []),
    ],
  };
}
