"""VoiceGuard inference API on a Hugging Face ZeroGPU Space (Gradio SDK).

The Space runs the same detector as the local app, with no shortcuts:
WavLM-Base+ + CNN-BiLSTM-Att (E7a) for the verdict, and the T1 segment model for the 0.16-s REAL / FAKE labels.
Both come from adfd.single.SingleModelAnalyzer with their trained checkpoints, which are downloaded from a Hub model
repo at startup and checked against MANIFEST.json (SHA-256).

Routes (one public port, 7860)
  GET  /health                     readiness, device, weight checksums and limits (JSON; CORS-restricted)
  POST /gradio_api/upload          Gradio file upload (multipart) -> server path
  POST /gradio_api/call/analyse    {"data": [{"path": ..., "meta": {"_type": "gradio.FileData"}}]} -> event id
  GET  /gradio_api/call/analyse/<event id>   server-sent events; the "complete" event carries
                                   [{"ok": true, "result": <the /predict JSON of api/main.py>}]
                                   or [{"ok": false, "status": 413, "error": "<message safe to show>"}]
  /                                a small Gradio page for trying the model by hand

Space settings (Settings -> Variables and secrets; nothing secret lives in the code)
  VOICEGUARD_WEIGHTS_REPO     Hub model repo with the checkpoints, e.g. <user>/voiceguard-weights   (variable)
  VOICEGUARD_ALLOWED_ORIGINS  comma-separated browser origins, e.g. https://voiceguard.pages.dev,https://localhost
  HF_TOKEN                    read token, only when the weights repo is private                     (secret)
  VOICEGUARD_MAX_UPLOAD_MB / VOICEGUARD_MAX_SECONDS  upload limits (defaults 20 MB / 180 s)
Run it locally (CPU or CUDA; the ZeroGPU decorator does nothing off Spaces):
  python scripts/deploy/build_space.py && VOICEGUARD_RUNS_DIR=<repo>/runs python build/hf-space/app.py
"""

from __future__ import annotations

import spaces  # noqa: I001  - ZeroGPU: must be imported before torch

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("VOICEGUARD_RUNS_DIR", str(ROOT / "runs"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from adfd.paths import configure_caches  # noqa: E402

configure_caches()

from adfd import __version__ as ADFD_VERSION  # noqa: E402
from adfd import registry, service  # noqa: E402
from adfd.inference import SR  # noqa: E402
from adfd.single import MODEL_RUN, TEMPORAL_RUN  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("voiceguard.space")

RUNS = Path(os.environ["VOICEGUARD_RUNS_DIR"])
NEEDED = {MODEL_RUN: ["best.pt", "reliability.json"], TEMPORAL_RUN: ["best.pt", "temporal_calibration.json"]}
ON_ZERO_GPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "true")
ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in os.environ.get("VOICEGUARD_ALLOWED_ORIGINS", "").split(",")
                   if o.strip()]
STATE: dict = {"status": "loading", "error": None, "weights": {}, "loaded_at": None, "load_s": None}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch_weights() -> dict:
    """Make sure both run folders are complete; download them from VOICEGUARD_WEIGHTS_REPO when they are not.
    Returns {run/file: {"bytes", "sha256"}} for the checkpoints actually loaded."""
    missing = [f"{r}/{f}" for r, fs in NEEDED.items() for f in fs if not (RUNS / r / f).exists()]
    manifest = None
    if missing:
        repo = os.environ.get("VOICEGUARD_WEIGHTS_REPO")
        if not repo:
            raise RuntimeError("weights missing and VOICEGUARD_WEIGHTS_REPO is not set")
        from huggingface_hub import snapshot_download

        log.info("downloading weights from %s", repo)
        snapshot_download(repo_id=repo, repo_type="model", local_dir=RUNS, token=os.environ.get("HF_TOKEN") or None,
                          allow_patterns=["MANIFEST.json"] + [f"{r}/*" for r in NEEDED])
    mf = RUNS / "MANIFEST.json"
    if mf.exists():
        manifest = json.loads(mf.read_text(encoding="utf-8"))
    out = {}
    for r in NEEDED:
        for f in NEEDED[r]:
            p = RUNS / r / f
            if not p.exists():
                raise RuntimeError(f"weights file {r}/{f} not found after download")
            if f != "best.pt":
                continue
            digest = _sha256(p)
            want = (manifest or {}).get("files", {}).get(f"{r}/{f}", {}).get("sha256")
            if want and want != digest:
                raise RuntimeError(f"{r}/{f} checksum mismatch: the download is corrupt or not the trained model")
            out[f"{r}/{f}"] = {"bytes": p.stat().st_size, "sha256": digest, "verified_against_manifest": bool(want)}
    return out


def device() -> str:
    if ON_ZERO_GPU:
        return "cuda"                      # ZeroGPU: CUDA is attached inside @spaces.GPU calls
    from adfd.device import best_device

    return best_device()


DEVICE = device()
ANALYZER = None
try:
    t0 = time.time()
    STATE["weights"] = fetch_weights()
    ANALYZER = registry.make_analyzer(registry.MODEL, DEVICE)
    if ANALYZER.temporal is None:
        raise RuntimeError("the segment model (T1) did not load")
    STATE.update(status="ok", loaded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 load_s=round(time.time() - t0, 1))
    log.info("E7a + T1 loaded on %s in %.1f s", DEVICE, time.time() - t0)
except Exception as e:  # noqa: BLE001 - keep the Space up so /health shows the failure
    STATE.update(status="error", error=f"{e.__class__.__name__}: {e}")
    log.error("model load failed: %s", STATE["error"])


def _gpu_seconds(x, name) -> int:
    """ZeroGPU time to reserve: the clip length drives the number of 4-s windows scored."""
    return int(min(120, 20 + 0.6 * len(x) / SR))


@spaces.GPU(duration=_gpu_seconds)
def _infer(x, name: str) -> dict:
    return service.payload(ANALYZER, x, name, run=registry.MODEL, timeline=True, explanation=True)


def analyse(audio: str | None) -> dict:
    """One uploaded recording -> {"ok": true, "result": {...}} or {"ok": false, "status", "error"}.
    The uploaded temp file is deleted as soon as it has been read; audio is never logged."""
    if ANALYZER is None:
        return {"ok": False, "status": 503, "error": "The model is not loaded on the server. Try again later."}
    if not audio:
        return {"ok": False, "status": 422, "error": "No file received."}
    path = Path(audio)
    try:
        name = service.check_name(path.name)
        size = path.stat().st_size
        service.check_size(size)
        data = path.read_bytes()
    except service.UploadError as e:
        return {"ok": False, "status": e.status, "error": e.message}
    finally:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        x = service.decode_upload(data, name)
    except service.UploadError as e:
        return {"ok": False, "status": e.status, "error": e.message}
    t0 = time.time()
    try:
        result = _infer(x, name)
    except gr.Error:
        raise                               # ZeroGPU quota / queue messages: shown to the user as they are
    except Exception as e:  # noqa: BLE001
        log.error("inference failed: %s", e.__class__.__name__)
        return {"ok": False, "status": 500, "error": "The analysis failed on the server. Try again."}
    result["elapsed_s"] = round(time.time() - t0, 2)
    return {"ok": True, "result": result}


api = FastAPI(title="VoiceGuard API", version=ADFD_VERSION, docs_url=None, redoc_url=None)
if ALLOWED_ORIGINS:
    api.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"], allow_credentials=False, max_age=600)


@api.get("/health")
def health() -> dict:
    return {"status": STATE["status"], "model_loaded": ANALYZER is not None, "version": ADFD_VERSION,
            "model": registry.MODEL, "segment_model": TEMPORAL_RUN, "device": DEVICE, "zero_gpu": ON_ZERO_GPU,
            "weights": STATE["weights"], "loaded_at": STATE["loaded_at"], "load_s": STATE["load_s"],
            "error": STATE["error"],
            "limits": {"max_upload_mb": service.MAX_BYTES / 2**20, "max_seconds": service.MAX_SECONDS,
                       "types": list(service.ALLOWED_EXTENSIONS)}}


with gr.Blocks(title="VoiceGuard API", analytics_enabled=False, delete_cache=(1800, 1800)) as demo:
    gr.Markdown("## VoiceGuard inference API\nWavLM + CNN-BiLSTM-Att (E7a) verdict with T1 segment labels. "
                "This page is for testing; the app talks to `/gradio_api/call/analyse`. Research prototype: "
                "every verdict can be wrong.")
    inp = gr.File(label="Audio (WAV, MP3, M4A, FLAC, OGG, AAC)", type="filepath",
                  file_types=list(service.ALLOWED_EXTENSIONS))
    out = gr.JSON(label="Result")
    gr.Button("Analyse", variant="primary").click(analyse, inp, out, api_name="analyse", concurrency_limit=1)

demo.queue(default_concurrency_limit=1, max_size=16)
app = gr.mount_gradio_app(api, demo, path="/", max_file_size=service.MAX_BYTES, ssr_mode=False,
                          footer_links=["api"])

if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "7860")),
                proxy_headers=True, forwarded_allow_ips="*", log_level="info")
