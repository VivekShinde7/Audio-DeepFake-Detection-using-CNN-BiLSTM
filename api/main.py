"""Audio deepfake detection REST API (FastAPI).

    uvicorn api.main:app --port 8000        # docs at /docs

Endpoints
  GET  /health    liveness + readiness: {"status": "ok" | "loading" | "error", "model_loaded": bool, ...}
  GET  /models    available models
  POST /predict   multipart audio file -> verdict ("Real" or "Fake" = SYNTHETIC), calibrated P(fake),
                  P(real) = 1 - P(fake), confidence = max(P(fake), P(real)), OOD warning, timeline
                  One model decides: WavLM + CNN-BiLSTM-Att (E7a), run e7a_wavlm_crnn_s42 (adfd.single).
                  query: model=<run name> (optional; only that model is offered), timeline=true|false
                  Also returns Real / Fake / No speech regions from the time-local analysis, the flagged
                  segments with severity and evidence, the segment model's 0.16-s REAL / FAKE labels (`temporal`),
                  a plain-language explanation (explanation=false skips the acoustic part) and a trust block.
The request checks and the response body are shared with the hosted Space (adfd.service).

Production settings (environment variables; see .env.example and PRODUCTION_SETUP.md)
  VOICEGUARD_ALLOWED_ORIGINS  comma-separated browser origins allowed by CORS (default: none, same-origin only)
  VOICEGUARD_PRELOAD          1 (default) loads the model at startup; 0 loads it on the first request
  VOICEGUARD_TIMEOUT_S        seconds one analysis may take before the request gets 504 (default 120)
  VOICEGUARD_MAX_UPLOAD_MB / VOICEGUARD_MAX_SECONDS   upload limits (adfd.service)
  ADFD_DEVICE                 cpu | cuda | mps (default: the GPU PyTorch can see, else the CPU)
Audio is decoded in memory, never written to disk and never logged.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from adfd.paths import configure_caches

configure_caches()

from adfd import __version__ as ADFD_VERSION  # noqa: E402
from adfd import registry, service  # noqa: E402

log = logging.getLogger("voiceguard.api")
MAX_BYTES = service.MAX_BYTES
TIMEOUT_S = float(os.environ.get("VOICEGUARD_TIMEOUT_S", "120"))
ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in os.environ.get("VOICEGUARD_ALLOWED_ORIGINS", "").split(",")
                   if o.strip()]
PRELOAD = os.environ.get("VOICEGUARD_PRELOAD", "1") != "0"


def _device() -> str:
    """ADFD_DEVICE if set, else the GPU PyTorch can see (CUDA, or MPS on Apple silicon), else the CPU."""
    from adfd.device import best_device

    return best_device()


DEVICE = _device()
STATE = {"status": "loading", "error": None}
_RUN_LOCK = threading.Lock()          # one analysis at a time: one model in memory, predictable RAM


@lru_cache(maxsize=4)
def analyzer(run: str):
    return registry.make_analyzer(run, DEVICE)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if PRELOAD:
        try:
            await run_in_threadpool(analyzer, registry.default_run().name)
            STATE.update(status="ok", error=None)
            log.info("model %s loaded on %s", registry.default_run().name, DEVICE)
        except Exception as e:  # noqa: BLE001 - keep serving /health so the failure is visible
            STATE.update(status="error", error=e.__class__.__name__)
            log.error("model failed to load: %s", e.__class__.__name__)
    yield


app = FastAPI(title="VoiceGuard audio deepfake detection API", version=ADFD_VERSION, lifespan=lifespan,
              description="Calibrated two-way Real / Fake verdicts for speech recordings, with time-local analysis. "
                          "Research prototype: every verdict can be wrong.")
if ALLOWED_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"], allow_credentials=False, max_age=600)


class Segment(BaseModel):
    start_s: float
    end_s: float
    p_fake: float | None          # None: no speech in this stretch (not scored)


class Region(BaseModel):
    label: str                    # "Real", "Fake" or "No speech"
    start_s: float
    end_s: float
    p_fake_mean: float | None


class FlaggedSegment(BaseModel):
    start_s: float
    end_s: float
    duration_s: float
    p_fake: float
    p_fake_peak: float
    severity: str                 # Low / Medium / High
    model_evidence: list[str] | None = None
    acoustic_evidence: list[str] | None = None


class Trust(BaseModel):
    level: str                    # very low / low / medium / high / very high (distance from the 50% line)
    models_agreeing: int          # always 1 (one model); kept for API compatibility
    n_members: int
    advice: str
    heldout_accuracy_pct: dict[str, float]   # test set -> accuracy of verdicts like this one


class Prediction(BaseModel):
    file: str
    model: str
    verdict: str                  # "Real" or "Fake" (shown as SYNTHETIC in the app)
    p_fake: float
    p_real: float
    confidence: float             # max(p_fake, p_real): the model's probability for its own call, not an accuracy
    model_label: str
    calibrated: bool
    out_of_distribution: bool
    ood_reasons: list[str]
    duration_s: float
    suspicious_segments: list[Segment]
    timeline: list[Segment] | None = None
    regions: list[Region] | None = None
    segments: list[FlaggedSegment] | None = None
    temporal: dict | None = None             # segment model: regions + 0.16-s frames (adfd.temporal)
    gate_reason: str | None = None
    trust: Trust | None = None
    explanation: list[str] | None = None


@app.exception_handler(Exception)
async def _unhandled(_request: Request, exc: Exception) -> JSONResponse:
    ref = uuid.uuid4().hex[:8]
    log.error("unhandled error %s (ref %s)", exc.__class__.__name__, ref)
    return JSONResponse({"detail": f"The analysis failed on the server (ref {ref}). Try again."}, status_code=500)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict:
    run = registry.default_run().name
    loaded = analyzer.cache_info().currsize > 0
    if loaded:
        status = "ok"
    elif STATE["status"] == "error":
        status = "error"
    else:
        status = "loading" if PRELOAD else "ok"          # lazy mode: ready, loads on the first request
    return {"status": status, "model_loaded": loaded, "version": ADFD_VERSION, "default_model": run,
            "model_available": run in registry.available(), "device": DEVICE, "error": STATE["error"],
            "limits": {"max_upload_mb": MAX_BYTES / 2**20, "max_seconds": service.MAX_SECONDS,
                       "types": list(service.ALLOWED_EXTENSIONS)}}


@app.get("/models")
def models() -> dict:
    return {"default": registry.default_run().name, "models": registry.available()}


async def _read_limited(file: UploadFile) -> bytes:
    """Read the upload in chunks and stop as soon as it passes the size limit (never buffers more)."""
    chunks, n = [], 0
    while chunk := await file.read(1 << 20):
        n += len(chunk)
        if n > MAX_BYTES:
            raise service.UploadError(413, f"The file is larger than {MAX_BYTES / 2**20:.0f} MB.")
        chunks.append(chunk)
    return b"".join(chunks)


def _analyse(run: str, data: bytes, name: str, timeline: bool, explanation: bool) -> dict:
    with _RUN_LOCK:
        x = service.decode_upload(data, name)
        return service.payload(analyzer(run), x, name, run=run, timeline=timeline, explanation=explanation)


@app.post("/predict", response_model=Prediction, response_model_exclude_none=True)
async def predict(file: UploadFile = File(...), model: str | None = Query(None, description="run name, see /models"),
                  timeline: bool = Query(False, description="include the per-window scores"),
                  explanation: bool = Query(True, description="acoustic explanation statements")) -> Prediction:
    run = model or registry.default_run().name
    if run not in registry.available():
        raise HTTPException(404, f"unknown model {run!r}; see /models")
    try:
        name = service.check_name(file.filename)
        data = await _read_limited(file)
        service.check_size(len(data))
        body = await asyncio.wait_for(run_in_threadpool(_analyse, run, data, name, timeline, explanation),
                                      timeout=TIMEOUT_S)
    except service.UploadError as e:
        raise HTTPException(e.status, e.message) from None
    except asyncio.TimeoutError:
        raise HTTPException(504, f"The analysis took longer than {TIMEOUT_S:.0f} s. Try a shorter clip.") from None
    finally:
        await file.close()
    return Prediction(**body)
