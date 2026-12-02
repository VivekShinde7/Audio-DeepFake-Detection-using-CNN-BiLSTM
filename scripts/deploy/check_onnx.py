"""Check the on-device ONNX model against the PyTorch app pipeline on real test clips.

    python scripts/deploy/check_onnx.py --n 200

For each sampled clip (In-the-Wild + ASVspoof 2019 LA eval, balanced real/fake):
  reference  adfd.inference.Analyzer (the app's E7a pipeline, PyTorch)
  onnx       the same steps re-implemented in plain numpy around onnxruntime (the logic the app ports to JS)
Reports P(fake) differences, verdict agreement with PyTorch and accuracy against the labels, for each ONNX file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def speech_bounds(x, top_db=40.0, frame=400, hop=160):
    n = len(x)
    if n < frame:
        return 0, n
    n_frames = 1 + (n - frame) // hop
    rms = np.array([np.sqrt(np.mean(x[i * hop:i * hop + frame].astype(np.float32) ** 2) + 1e-12)
                    for i in range(n_frames)])
    db = 20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12)
    v = np.flatnonzero(db > -top_db)
    if v.size == 0:
        return 0, n
    return int(v[0] * hop), int(min(n, v[-1] * hop + frame))


def windows(x, crop=64000, hop=16000):
    s, e = speech_bounds(x)
    if e - s <= crop:
        return [(s, e)]
    starts = list(range(s, e - crop + 1, hop))
    if starts[-1] + crop < e:
        starts.append(e - crop)
    return [(a, a + crop) for a in starts]


def fit(seg, n=64000):
    if len(seg) >= n:
        return seg[:n]
    if len(seg) == 0:
        return np.zeros(n, np.float32)
    return np.tile(seg, int(np.ceil(n / len(seg))))[:n]


def onnx_file_logit(sess, x):
    zs = [float(sess.run(None, {"wav": fit(x[a:b]).astype(np.float32)[None]})[0][0]) for a, b in windows(x)]
    return float(np.mean(zs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--onnx", nargs="+", default=[str(ROOT / "build/onnx/e7a.onnx"), str(ROOT / "build/onnx/e7a.int8.onnx")])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import onnxruntime as ort

    from adfd.inference import Analyzer, load_audio
    from adfd.paths import load_paths

    paths = load_paths()
    rng = np.random.default_rng(1)
    picks = []
    for man, root, k in (("in_the_wild.csv", "in_the_wild", int(args.n * 0.7)),
                         ("asvspoof2019_la.csv", "asvspoof2019_la", args.n - int(args.n * 0.7))):
        df = pd.read_csv(ROOT / "data/manifests" / man)
        if "split" in df:
            df = df[df.split.isin(["test", "eval"])]
        df = df[df.duration_s <= 30]
        for lab in (0, 1):
            d = df[df.label == lab]
            picks += [(root, r.path, int(r.label)) for r in d.sample(k // 2, random_state=int(rng.integers(1e9))).itertuples()]
    an = Analyzer(paths.runs_dir / "e7a_wavlm_crnn_s42", args.device)
    meta = json.loads((ROOT / "build/onnx/e7a.meta.json").read_text())
    a, b = meta["calibration"]["a"], meta["calibration"]["b"]
    prob = lambda z: 1 / (1 + np.exp(-(a * z + b)))  # noqa: E731
    sessions = {Path(p).name: ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in args.onnx}

    rows = []
    for i, (root, rel, lab) in enumerate(picks):
        x = load_audio(Path(paths.datasets[root]) / rel)
        r = an.analyze(x)
        row = {"file": rel, "label": lab, "torch_p": r["p_fake"]}
        for name, s in sessions.items():
            t = time.perf_counter()
            row[name] = float(prob(onnx_file_logit(s, x)))
            row[name + "_s"] = time.perf_counter() - t
        rows.append(row)
        if i % 20 == 0:
            print(i, row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "build/onnx/check.csv", index=False)
    # which label value is "fake"? the manifest convention: compare with the PyTorch verdicts
    fake_lab = int(df.groupby("label").torch_p.mean().idxmax())
    y = (df.label == fake_lab).astype(int)
    print(f"\n{len(df)} clips; fake label value = {fake_lab}")
    print(f"torch accuracy {100 * ((df.torch_p >= 0.5).astype(int) == y).mean():.1f}%")
    for name in sessions:
        d = (df[name] - df.torch_p).abs()
        agree = ((df[name] >= 0.5) == (df.torch_p >= 0.5)).mean()
        acc = ((df[name] >= 0.5).astype(int) == y).mean()
        print(f"{name}: |dp| mean {d.mean():.4f} max {d.max():.4f}; verdict agreement {100 * agree:.1f}%; "
              f"accuracy {100 * acc:.1f}%; mean time/clip {df[name + '_s'].mean():.2f} s")


if __name__ == "__main__":
    main()
