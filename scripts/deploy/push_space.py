"""Build the Space bundle and upload it to a Hugging Face Space (code only; weights come from the weights repo).

    hf auth login                                                  # once, with a WRITE token
    python scripts/deploy/push_space.py --space <user>/voiceguard-api

Create the Space once in the browser first (SDK: Gradio, Hardware: ZeroGPU) — free accounts cannot pick ZeroGPU
from the API. Then set its variables (VOICEGUARD_WEIGHTS_REPO, VOICEGUARD_ALLOWED_ORIGINS) in Settings.
Every run of this script is a redeploy: the Space rebuilds and restarts with the new code.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_space import ROOT, build  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True, help="<user>/<space name>")
    a = ap.parse_args()
    out = build(ROOT / "build" / "hf-space")
    from huggingface_hub import HfApi

    api = HfApi()
    if not api.repo_exists(a.space, repo_type="space"):
        sys.exit(f"Space {a.space} does not exist. Create it at https://huggingface.co/new-space "
                 "(SDK Gradio, hardware ZeroGPU), then run this again.")
    api.upload_folder(repo_id=a.space, repo_type="space", folder_path=str(out),
                      delete_patterns=["src/**", "*.py", "configs/**", "experiments/**"],
                      commit_message="Deploy VoiceGuard API")
    print(f"pushed; build logs: https://huggingface.co/spaces/{a.space}?logs=build")
    print(f"API base URL:       https://{a.space.replace('/', '-').replace('_', '-').lower()}.hf.space")


if __name__ == "__main__":
    main()
