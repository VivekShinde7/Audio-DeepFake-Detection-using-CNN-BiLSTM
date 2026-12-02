"""Fixture for web/scripts/test-pipeline.mjs: a few real clips through the PC pipeline (adfd.inference.Analyzer).

    python scripts/deploy/pipeline_fixture.py        # -> build/onnx/fixture/{NAME}.f32 + fixture.json

For each clip: the decoded 16 kHz audio (raw float32), the speech region, the window spans, the window logits
and the calibrated P(fake) the PC app reports; for the T1 segment model the window starts, each window's frame
logits and the final per-frame P(fake) and labels (adfd.temporal). The Node test recomputes all of it in
JavaScript from the same audio and network outputs and must match.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from adfd.inference import Analyzer, load_audio  # noqa: E402
from adfd.paths import load_paths  # noqa: E402
from adfd.temporal import TemporalAnalyzer  # noqa: E402

CLIPS = [("in_the_wild", "0.wav"), ("in_the_wild", "1.wav"), ("in_the_wild", "22108.wav"), ("in_the_wild", "18640.wav"),
         ("asvspoof2019_la", "ASVspoof2019_LA_eval/flac/LA_E_2834763.flac"),
         ("asvspoof2019_la", "ASVspoof2019_LA_eval/flac/LA_E_8877452.flac"),
         ("partialspoof", "eval/con_wav/CON_E_0000000.wav"), ("partialspoof", "eval/con_wav/CON_E_0000001.wav")]


def main() -> None:
    p = load_paths()
    out = ROOT / "build" / "onnx" / "fixture"
    out.mkdir(parents=True, exist_ok=True)
    an = Analyzer(p.runs_dir / "e7a_wavlm_crnn_s42", "cuda")
    ta = TemporalAnalyzer(p.runs_dir / "t1_wavlm_crnn_temporal_s42", "cuda", batch=1)
    rows_t1: list = []
    orig = ta.model.forward_frames

    def capture(wav):                       # record every window's frame logits, in window order
        c, f = orig(wav)
        rows_t1.append(f.float().cpu().numpy()[0].tolist())
        return c, f

    ta.model.forward_frames = capture
    rows = []
    for root, rel in CLIPS:
        x = load_audio(Path(p.datasets[root]) / rel)
        r = an.analyze(x)
        name = Path(rel).stem
        rows_t1.clear()
        t = ta.analyze(x)
        x.astype("<f4").tofile(out / f"{name}.f32")
        rows.append({"name": name, "region": list(an.region(x)), "spans": [list(s) for s in an.windows(x)],
                     "logits": [w["logit"] for w in r["timeline"]], "p_fake": r["p_fake"], "verdict": r["verdict"],
                     "t1_rows": list(rows_t1), "t1_p": [fr["p_fake"] for fr in t["frames"]],
                     "t1_labels": [fr["label"] for fr in t["frames"]], "t1_fake_pct": t["pct_of_speech"]["FAKE"]})
        print(name, r["verdict"], round(r["p_fake"], 4), len(rows[-1]["spans"]), "windows")
    (out / "fixture.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
