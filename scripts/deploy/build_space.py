"""Assemble the Hugging Face Space folder (code only, no weights) in build/hf-space/.

    python scripts/deploy/build_space.py                  # -> build/hf-space/
    python scripts/deploy/build_space.py --out other/dir

Contents: deploy/hf-space/{app.py, requirements.txt, README.md}, configs/paths.yaml (from paths.space.yaml),
the adfd package (src/adfd, no caches), and the two small data files inference reads
(experiments/forensics/reference.json, experiments/error_analysis_e7a/error_analysis.json).
The checkpoints are NOT copied: the Space downloads them from the weights repo (scripts/deploy/upload_weights.py).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPACE = ROOT / "deploy" / "hf-space"
DATA_FILES = ["experiments/forensics/reference.json", "experiments/error_analysis_e7a/error_analysis.json"]


def build(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("app.py", "requirements.txt", "README.md"):
        shutil.copy2(SPACE / f, out / f)
    (out / "configs").mkdir()
    shutil.copy2(SPACE / "paths.space.yaml", out / "configs" / "paths.yaml")
    shutil.copytree(ROOT / "src" / "adfd", out / "src" / "adfd",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for rel in DATA_FILES:
        src = ROOT / rel
        if not src.exists():
            raise SystemExit(f"missing {rel}; it is part of the repository and needed for the trust/forensics panels")
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / rel)
    (out / ".gitignore").write_text("runs/\n.cache/\n__pycache__/\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "hf-space")
    out = build(ap.parse_args().out)
    n = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"Space bundle: {out} ({n} files)")


if __name__ == "__main__":
    main()
