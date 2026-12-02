// Checks src/pipeline.js against the PC pipeline on real clips (fixture from scripts/deploy/pipeline_fixture.py):
// same speech region, same 4-s window spans, same P(fake) and verdict from the same window logits.
//   node scripts/test-pipeline.mjs
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { summarise, t1Combine, t1Plan, t1Temporal, windows } from "../src/pipeline.js";

const dir = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "build", "onnx", "fixture");
const rows = JSON.parse(readFileSync(join(dir, "fixture.json"), "utf8"));
let fail = 0;
for (const r of rows) {
  const b = readFileSync(join(dir, `${r.name}.f32`));
  const x = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const w = windows(x);
  const sameRegion = w.region[0] === r.region[0] && w.region[1] === r.region[1];
  const sameSpans = JSON.stringify(w.spans) === JSON.stringify(r.spans);
  const res = summarise({ x, region: w.region, spans: w.spans, logits: r.logits, fileName: r.name, elapsed: 0 });
  const dp = Math.abs(res.p_fake - r.p_fake);
  // T1: same windows, same per-frame P(fake) and labels from the same window frame logits
  const plan = t1Plan(x);
  const t1 = t1Temporal(x, t1Combine(plan, r.t1_rows));
  const t1Windows = plan.starts.length === r.t1_rows.length;
  const t1dp = Math.max(...t1.frames.map((f, k) => Math.abs(f.p_fake - r.t1_p[k])));
  const t1lab = t1.frames.length === r.t1_labels.length && t1.frames.every((f, k) => f.label === r.t1_labels[k]);
  const ok = sameRegion && sameSpans && dp < 1e-6 && res.verdict === r.verdict && t1Windows && t1dp < 1e-5 && t1lab;
  if (!ok) fail++;
  console.log(`${ok ? "ok  " : "FAIL"} ${r.name}: region ${w.region} vs ${r.region}; ${w.spans.length}/${r.spans.length} windows` +
    `${sameSpans ? "" : " (spans differ)"}; P(fake) ${res.p_fake.toFixed(6)} vs ${r.p_fake.toFixed(6)}; ${res.verdict}; ` +
    `${res.timeline.length} timeline steps, ${res.segments.length} flagged; T1 ${plan.starts.length}/${r.t1_rows.length} windows, ` +
    `${t1.frames.length} frames, max dp ${t1dp.toExponential(1)}, labels ${t1lab ? "same" : "DIFFER"}, FAKE ${t1.pct_of_speech.FAKE.toFixed(1)}% vs ${r.t1_fake_pct.toFixed(1)}%`);
}
console.log(fail ? `${fail} of ${rows.length} failed` : `all ${rows.length} clips match`);
process.exit(fail ? 1 : 0);
