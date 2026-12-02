// Post-build check for the production bundle (web/dist): no localhost / private URLs, no http:// API, no secrets.
//   npm run build && npm run check:prod
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

const files = [];
(function walk(d) {
  for (const n of readdirSync(d)) {
    const p = join(d, n);
    if (statSync(p).isDirectory()) walk(p);
    else if (/\.(html|js|css|json|txt)$/.test(n)) files.push(p);
  }
})("dist");

const bad = [
  [/https?:\/\/(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(:\d+)?/g, "local URL"],
  [/https?:\/\/(10\.|192\.168\.)[\d.]+/g, "private-network URL"],
  [/hf_[A-Za-z0-9]{30,}/g, "Hugging Face token"],
  [/(api[_-]?key|secret|password)\s*[:=]\s*["'][^"']{8,}/gi, "secret-looking value"],
];
let fail = 0;
for (const f of files) {
  const s = readFileSync(f, "utf8");
  for (const [re, what] of bad) {
    for (const m of s.matchAll(re)) { console.log(`FAIL ${what} in ${f}: ${m[0]}`); fail++; }
  }
}
const html = readFileSync("dist/index.html", "utf8");
const csp = html.match(/connect-src ([^;]+);/)?.[1] || "";
console.log(`CSP connect-src: ${csp}`);
if (!/https:\/\//.test(csp)) console.log("note: no API origin in CSP (on-device-only build: the Android app runs the model itself)");
console.log(fail ? `${fail} problem(s) in ${files.length} files` : `OK: ${files.length} files clean`);
process.exit(fail ? 1 : 0);
