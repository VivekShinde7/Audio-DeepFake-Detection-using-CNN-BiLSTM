// On-device analysis: the E7a model runs on the phone (E7aPlugin, ONNX Runtime), no server.
// The steps are the PC app's (adfd.inference.Analyzer + adfd.single), ported to JavaScript:
//   1. decode, downmix, resample to 16 kHz (the WebView's decoder and resampler)
//   2. speech region: frames of 400 samples, hop 160, within 40 dB of the loudest frame (adfd.data.silence)
//   3. 4-s windows over the speech region, hop 1 s, short regions repeat-padded (adfd.data.datasets.fit_length)
//   4. one spoof logit per window; file logit = mean; P(fake) = sigmoid(a*z + b) with E7a's dev calibration
//   5. verdict: SYNTHETIC if P(fake) >= 0.5
//   6. timeline (display only): every 1-s step gets the mean calibrated log-odds of the speech windows covering
//      its centre. The PC app scores an extra 0.5-s grid for this; the phone reuses the verdict windows (1 s).
//   7. segment labels: the T1 model labels every 0.16 s REAL / FAKE / NO SPEECH (adfd.temporal), as on the PC.
//      It never changes the verdict.
// The result has the same shape as the API's /predict body, so main.js renders either.
import { Capacitor, registerPlugin } from "@capacitor/core";
import META from "./e7a.meta.json";
import { SR, fit, summarise, t1Combine, t1Plan, t1Temporal, toBase64, windows } from "./pipeline.js";

const E7a = registerPlugin("E7a");

export const available = () => Capacitor.isNativePlatform();
export const MODEL_LABEL = META.label;

let loading = null;
/** Open both models once (the first launch copies ~250 MB out of the APK, several seconds). */
export function loadModel() {
  if (!loading) {
    loading = E7a.load({ model: "e7a" }).then(async (r) => { await E7a.load({ model: "t1" }); return r; })
      .catch((e) => { loading = null; throw e; });
  }
  return loading;
}

/** File -> Float32Array mono 16 kHz in [-1, 1]. */
export async function decode(file) {
  const buf = await file.arrayBuffer();
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  let audio;
  try { audio = await ctx.decodeAudioData(buf); } finally { ctx.close?.(); }
  const n = Math.max(1, Math.ceil(audio.duration * SR));
  const off = new OfflineAudioContext(1, n, SR);
  const src = off.createBufferSource();
  // downmix = channel mean (as the PC app), then the offline context resamples to 16 kHz
  const mono = off.createBuffer(1, audio.length, audio.sampleRate);
  const out = mono.getChannelData(0);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const ch = audio.getChannelData(c);
    for (let i = 0; i < ch.length; i++) out[i] += ch[i] / audio.numberOfChannels;
  }
  src.buffer = mono;
  src.connect(off.destination);
  src.start();
  const r = (await off.startRendering()).getChannelData(0);
  for (let i = 0; i < r.length; i++) r[i] = Math.max(-1, Math.min(1, r[i]));
  return { x: r, peaksSource: audio };
}

/**
 * Analyse one file on the device. onStage(stage, detail) with stage "decode" | "load" | "analyse";
 * detail for "analyse" is {done, total}. `signal` (AbortSignal) cancels between windows.
 */
export async function analyseLocal(file, onStage, signal) {
  const t0 = performance.now();
  onStage("decode");
  const { x } = await decode(file);
  const dur = x.length / SR;
  if (dur < 0.5) throw Object.assign(new Error("The recording is shorter than 0.5 s."), { kind: "rejected" });
  onStage("load");
  await loadModel();
  const { region, spans } = windows(x);
  const plan = t1Plan(x);
  const total = spans.length + plan.starts.length;
  const stop = () => { if (signal?.aborted) throw Object.assign(new Error("Cancelled."), { kind: "cancelled" }); };
  const logits = [];
  for (let i = 0; i < spans.length; i++) {
    stop();
    onStage("analyse", { done: i, total, what: "verdict" });
    const [a, b] = spans[i];
    const r = await E7a.score({ model: "e7a", wav: toBase64(fit(x.subarray(a, b))) });
    logits.push(r.logit);
  }
  const rows = [];
  for (let i = 0; i < plan.starts.length; i++) {
    stop();
    onStage("analyse", { done: spans.length + i, total, what: "segments" });
    const r = await E7a.score({ model: "t1", wav: toBase64(plan.input(i)) });
    rows.push(r.frames);
  }
  onStage("analyse", { done: total, total, what: "segments" });
  const t1 = t1Temporal(x, t1Combine(plan, rows));
  return summarise({ x, region, spans, logits, t1, fileName: file.name, elapsed: (performance.now() - t0) / 1000 });
}
