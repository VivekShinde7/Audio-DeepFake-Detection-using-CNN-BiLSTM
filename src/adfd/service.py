"""Upload checks and the JSON result shared by the REST API (api/main.py) and the hosted Space (deploy/hf-space/app.py).

    x = decode_upload(data, "clip.m4a")            # raises UploadError(status, message) on bad input
    body = payload(analyzer, x, "clip.m4a")        # the /predict JSON (real E7a verdict + T1 segment labels)

Nothing here changes how a file is scored: payload() calls the production analyzer (adfd.single.SingleModelAnalyzer,
E7a + the T1 segment model) exactly as the app does and only reshapes its result. Audio is decoded in memory and is
never written to disk or logged.

Limits (environment variables, read at import):
  VOICEGUARD_MAX_UPLOAD_MB   largest accepted upload in MB (default 20)
  VOICEGUARD_MAX_SECONDS     longest accepted recording in seconds (default 180)
"""

from __future__ import annotations

import os
from pathlib import PurePath

from adfd import trust
from adfd.inference import SR, load_audio

ALLOWED_EXTENSIONS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac")
MAX_BYTES = int(float(os.environ.get("VOICEGUARD_MAX_UPLOAD_MB", "20")) * 2**20)
MAX_SECONDS = float(os.environ.get("VOICEGUARD_MAX_SECONDS", "180"))
MIN_SECONDS = 0.25


class UploadError(Exception):
    """A request the service refuses, with the HTTP status and a message safe to show to the user."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def check_name(filename: str | None) -> str:
    """The upload's file name (base name only); refuses extensions outside ALLOWED_EXTENSIONS."""
    name = PurePath(filename or "upload").name[:200] or "upload"
    if not name.lower().endswith(ALLOWED_EXTENSIONS):
        raise UploadError(415, "Unsupported file type. Use WAV, MP3, M4A, FLAC, OGG or AAC.")
    return name


def check_size(n_bytes: int) -> None:
    if n_bytes == 0:
        raise UploadError(422, "The file is empty.")
    if n_bytes > MAX_BYTES:
        raise UploadError(413, f"The file is larger than {MAX_BYTES / 2**20:.0f} MB.")


def decode_upload(data: bytes, filename: str | None, check_type: bool = True) -> "np.ndarray":  # noqa: F821
    """Validate and decode one upload to float32 mono 16 kHz (the model's input), all in memory."""
    if check_type:
        check_name(filename)
    check_size(len(data))
    try:
        x = load_audio(data)
    except Exception as e:  # noqa: BLE001 - any decoder failure means the bytes are not readable audio
        raise UploadError(415, "Could not read this file as audio. Is it a valid recording?") from e
    dur = len(x) / SR
    if dur < MIN_SECONDS:
        raise UploadError(422, f"The recording is shorter than {MIN_SECONDS} s.")
    if dur > MAX_SECONDS:
        raise UploadError(413, f"The recording is {dur:.0f} s long; the limit is {MAX_SECONDS:.0f} s. "
                               "Trim it and try again.")
    return x


def _flagged(s: dict) -> dict:
    ev = s.get("evidence") or {}
    out = {k: s[k] for k in ("start_s", "end_s", "duration_s", "p_fake", "p_fake_peak", "severity")}
    out["model_evidence"] = ev.get("model")
    out["acoustic_evidence"] = [a["statement"] for a in ev["acoustic"]] if "acoustic" in ev else None
    return out


def _seg(w: dict) -> dict:
    return {"start_s": w["start_s"], "end_s": w["end_s"], "p_fake": w["p_fake"]}


def payload(an, x, filename: str, run: str | None = None, timeline: bool = True, explanation: bool = True) -> dict:
    """The /predict body for decoded audio x, from the production analyzer `an` (real model, real preprocessing)."""
    res = an.analyze(x, explain=explanation)
    t = trust.assess(res["p_fake"], [res["p_fake"]])
    p = float(res["p_fake"])
    body = {
        "file": filename, "model": run or res.get("model") or an.name, "model_label": res.get("model_label", an.name),
        "verdict": res["verdict"], "p_fake": p, "p_real": 1.0 - p, "confidence": max(p, 1.0 - p),
        "calibrated": res["calibrated"], "out_of_distribution": res["out_of_distribution"],
        "ood_reasons": res["ood_reasons"], "duration_s": res["duration_s"],
        "suspicious_segments": [_seg(w) for w in res["suspicious_segments"]],
        "timeline": [_seg(w) for w in res["timeline"]] if timeline else None,
        "regions": [{k: r[k] for k in ("label", "start_s", "end_s", "p_fake_mean")} for r in res["regions"]],
        "segments": [_flagged(s) for s in res["segments"]],
        "temporal": res.get("temporal"),
        "gate_reason": res.get("gate_reason"),
        "trust": {"level": t["level"], "models_agreeing": t["agree"], "n_members": t["n_members"],
                  "advice": t["advice"], "heldout_accuracy_pct": {k: v["accuracy_pct"] for k, v in t["sets"].items()}},
        "explanation": res["explanation"]["lines"] if "explanation" in res else None,
    }
    return body
