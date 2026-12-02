"""Export the app's models to ONNX for on-device inference (the Android app, web/src/local.js).

    python scripts/deploy/export_onnx.py                 # both models -> build/onnx/{e7a,t1}.onnx + .int8.onnx
    python scripts/deploy/export_onnx.py --models e7a    # one model
    python scripts/deploy/export_onnx.py --meta-only     # only web/src/e7a.meta.json

E7a (verdict, runs/e7a_wavlm_crnn_s42)
  input  "wav"    float32 (1, 64000): one 4-s window, trimmed / repeat-padded like adfd.inference.Analyzer._prep
  output "logit"  float32 (1,): raw spoof logit; the app averages windows and applies the Platt calibration
T1 (0.16-s segment labels, runs/t1_wavlm_crnn_temporal_s42)
  input  "wav"    float32 (1, 64400): 25 frames x 2560 samples + 400 (adfd.data.partialspoof.samples_for(25))
  outputs "clip" (1,) and "frames" (1, 25): frame logits; the app overlaps windows like adfd.temporal
The int8 files quantize only MatMul/Gemm weights (dynamic, per output channel); convolutions and the LSTM stay fp32.
Per-tensor int8 changed 6.5% of E7a verdicts on 200 test clips; per-channel matches PyTorch
(scripts/deploy/check_onnx.py). A small JSON (web/src/e7a.meta.json, copy in build/onnx) carries the calibration,
preprocessing constants and the held-out trust table the client needs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from adfd.models import build_model  # noqa: E402

RUNS = ROOT / "runs"
MODELS = {
    "e7a": {"run": "e7a_wavlm_crnn_s42", "samples": 64000, "frames": False},
    "t1": {"run": "t1_wavlm_crnn_temporal_s42", "samples": 25 * 2560 + 400, "frames": True},
}


class Clip(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, wav):
        return self.model(wav)


class Frames(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, wav):
        return self.model.forward_frames(wav)


def export(name: str, out: Path, opset: int) -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    spec = MODELS[name]
    ckpt = torch.load(RUNS / spec["run"] / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    cfg["model"]["frontend"]["grad_checkpointing"] = False
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    net = (Frames(model) if spec["frames"] else Clip(model)).eval()
    names = ["clip", "frames"] if spec["frames"] else ["logit"]

    x = torch.from_numpy((0.05 * np.random.default_rng(0).standard_normal((1, spec["samples"]))).astype(np.float32))
    with torch.no_grad():
        ref = net(x)
    ref = [r.numpy() for r in ref] if spec["frames"] else [ref.numpy()]

    fp32 = out / f"{name}.onnx"
    torch.onnx.export(net, (x,), str(fp32), input_names=["wav"], output_names=names,
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    got = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).run(None, {"wav": x.numpy()})
    print(f"wrote {fp32} {fp32.stat().st_size / 2**20:.1f} MB; max |torch - onnx| per output:",
          [float(np.abs(a - b).max()) for a, b in zip(ref, got)])

    int8 = out / f"{name}.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
                     per_channel=True)
    q = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"]).run(None, {"wav": x.numpy()})
    print(f"wrote {int8} {int8.stat().st_size / 2**20:.1f} MB; max |torch - int8| per output:",
          [float(np.abs(a - b).max()) for a, b in zip(ref, q)])


def write_meta(out: Path) -> None:
    rel = json.loads((RUNS / MODELS["e7a"]["run"] / "reliability.json").read_text(encoding="utf-8"))
    tcal = json.loads((RUNS / MODELS["t1"]["run"] / "temporal_calibration.json").read_text(encoding="utf-8"))
    meta = {
        "model": MODELS["e7a"]["run"], "label": "WavLM + CNN-BiLSTM-Att (E7a)", "sample_rate": 16000, "crop": 64000,
        "hop": 16000, "pad_mode": "repeat", "trim_top_db": 40.0, "trim_frame": 400, "trim_hop": 160,
        "decision_p": 0.5, "calibration": {"a": rel["calibration"]["a"], "b": rel["calibration"]["b"]},
        "trust": trust_table(),
        "t1": {"model": MODELS["t1"]["run"], "frame_s": 0.16, "frame_hop": 2560, "extra": 400, "win_frames": 25,
               "hop_frames": 12, "speech_min_frac": 0.3,
               "calibration": {"a": tcal["a"], "b": tcal["b"]}},
    }
    for f in (out / "e7a.meta.json", ROOT / "web" / "src" / "e7a.meta.json"):
        f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print("wrote", f)


def trust_table() -> list[dict]:
    """adfd.trust per confidence band (|p - 0.5| < 0.1, 0.2, 0.3, 0.4, above), for the app's trust panel."""
    from adfd import trust

    rows = []
    for p in (0.55, 0.65, 0.75, 0.85, 0.95):
        t = trust.assess(p, [p])
        rows.append({"level": t["level"], "advice": t["advice"],
                     "heldout_accuracy_pct": {k: round(v["accuracy_pct"], 1) for k, v in t["sets"].items()}})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--out", default=str(ROOT / "build" / "onnx"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--meta-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.meta_only:
        for name in args.models:
            export(name, out, args.opset)
    write_meta(out)


if __name__ == "__main__":
    main()
