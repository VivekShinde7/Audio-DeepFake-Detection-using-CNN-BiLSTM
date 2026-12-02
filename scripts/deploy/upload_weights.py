"""Upload the two trained checkpoints the app uses to a Hugging Face model repo (with a SHA-256 manifest).

    hf auth login                                                    # once, with a WRITE token
    python scripts/deploy/upload_weights.py --repo <user>/voiceguard-weights
    python scripts/deploy/upload_weights.py --repo <user>/voiceguard-weights --private   # then set HF_TOKEN in the Space
    python scripts/deploy/upload_weights.py --dry-run                # only write and print the manifest

Uploads runs/e7a_wavlm_crnn_s42/{best.pt, reliability.json, train_summary.json} and
runs/t1_wavlm_crnn_temporal_s42/{best.pt, temporal_calibration.json, train_summary.json} (about 770 MB) plus
MANIFEST.json. The Space checks every best.pt against MANIFEST.json before loading it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {"e7a_wavlm_crnn_s42": ["best.pt", "reliability.json", "train_summary.json"],
         "t1_wavlm_crnn_temporal_s42": ["best.pt", "temporal_calibration.json", "train_summary.json"]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def manifest(runs: Path) -> dict:
    files = {}
    for run, names in FILES.items():
        for n in names:
            p = runs / run / n
            if not p.exists():
                sys.exit(f"missing {p}: the app's trained model files must be in runs/ first")
            files[f"{run}/{n}"] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    return {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": "WavLM-Base+ + CNN-BiLSTM-Att (E7a) and T1 segment model", "files": files}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", help="<user>/<name> of the model repo to create or update")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--private", action="store_true", help="create the repo private (the Space then needs HF_TOKEN)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    m = manifest(a.runs)
    (a.runs / "MANIFEST.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    for k, v in m["files"].items():
        print(f"{k:55s} {v['bytes'] / 2**20:8.1f} MB  {v['sha256'][:16]}")
    if a.dry_run:
        return
    if not a.repo:
        sys.exit("--repo is required (or use --dry-run)")
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo, repo_type="model", private=a.private, exist_ok=True)
    patterns = ["MANIFEST.json"] + [f"{r}/{n}" for r, ns in FILES.items() for n in ns]
    api.upload_folder(repo_id=a.repo, repo_type="model", folder_path=str(a.runs), allow_patterns=patterns,
                      commit_message="VoiceGuard checkpoints (E7a + T1) with SHA-256 manifest")
    print(f"uploaded to https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
