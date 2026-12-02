"""Check the on-device T1 segment model (ONNX int8) against PyTorch on PartialSpoof eval clips.

    python scripts/deploy/check_t1_onnx.py --n 60

Both sides run the exact adfd.temporal.TemporalAnalyzer logic (windows, centre weights, calibration, silence);
only the network differs: PyTorch vs onnxruntime with build/onnx/t1.int8.onnx. Reports the share of 0.16-s
frames that get the same label and the share of clips whose FAKE % of speech differs by more than 5 points.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--onnx", default=str(ROOT / "build/onnx/t1.int8.onnx"))
    args = ap.parse_args()

    import onnxruntime as ort

    from adfd.inference import load_audio
    from adfd.paths import load_paths
    from adfd.temporal import TemporalAnalyzer

    p = load_paths()
    files = sorted((Path(p.datasets["partialspoof"]) / "eval" / "con_wav").glob("*.wav"))
    rng = np.random.default_rng(0)
    files = [files[i] for i in rng.choice(len(files), args.n, replace=False)]
    ref = TemporalAnalyzer(p.runs_dir / "t1_wavlm_crnn_temporal_s42", "cpu", batch=1)
    dev = TemporalAnalyzer(p.runs_dir / "t1_wavlm_crnn_temporal_s42", "cpu", batch=1)
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

    def onnx_frames(wav):
        c, f = sess.run(None, {"wav": wav.numpy().astype(np.float32)})
        return torch.from_numpy(c), torch.from_numpy(f)

    dev.model.forward_frames = onnx_frames
    same, total, big = 0, 0, 0
    for i, f in enumerate(files):
        x = load_audio(f)
        a, b = ref.analyze(x), dev.analyze(x)
        la = [fr["label"] for fr in a["frames"]]
        lb = [fr["label"] for fr in b["frames"]]
        same += sum(u == v for u, v in zip(la, lb))
        total += len(la)
        d = abs(a["pct_of_speech"]["FAKE"] - b["pct_of_speech"]["FAKE"])
        big += d > 5
        if i % 10 == 0:
            print(f"{i} {f.name}: frames same {np.mean([u == v for u, v in zip(la, lb)]):.3f}, "
                  f"FAKE% torch {a['pct_of_speech']['FAKE']:.1f} onnx {b['pct_of_speech']['FAKE']:.1f}", flush=True)
    print(f"\n{len(files)} clips, {total} frames: same label {100 * same / total:.2f}%; "
          f"clips with FAKE% off by >5 points: {big}")


if __name__ == "__main__":
    main()
