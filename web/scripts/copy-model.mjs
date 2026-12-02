// Copies the on-device models (E7a verdict, T1 segments) into the Android app's assets. They are too large for
// git and are not part of web/dist.
//   build them first:  python scripts/deploy/export_onnx.py   (repository root) -> build/onnx/{e7a,t1}.int8.onnx
import { copyFileSync, existsSync, mkdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
for (const name of ["e7a", "t1"]) {
  const src = join(web, "..", "build", "onnx", `${name}.int8.onnx`);
  const dst = join(web, "android", "app", "src", "main", "assets", "models", `${name}.int8.onnx`);
  if (!existsSync(src)) {
    console.error(`missing ${src}\nRun "python scripts/deploy/export_onnx.py" in the repository root first.`);
    process.exit(1);
  }
  mkdirSync(dirname(dst), { recursive: true });
  if (!existsSync(dst) || statSync(dst).size !== statSync(src).size || statSync(dst).mtimeMs < statSync(src).mtimeMs) {
    copyFileSync(src, dst);
    console.log(`copied ${name} -> ${dst} (${(statSync(dst).size / 2 ** 20).toFixed(1)} MB)`);
  } else console.log(`${name} already in place`);
}
