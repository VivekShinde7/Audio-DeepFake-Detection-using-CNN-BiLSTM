"""End-to-end check of a running VoiceGuard API (local or the deployed Space), using the same HTTP calls as the web app.

    python scripts/deploy/smoke_test.py --base https://<user>-voiceguard-api.hf.space \
        --origin https://voiceguard.pages.dev --file real.flac --file fake.flac --file mixed.wav

Checks
  1. GET /health: status ok, model loaded, checkpoint SHA-256 values reported
  2. CORS: the allowed --origin gets Access-Control-Allow-Origin, https://evil.example does not
  3. each --file: upload -> call analyse -> read the SSE result; prints verdict, P(fake) and the segment regions
  4. a non-audio upload is refused with a clear message
Exit code 0 only when every check passes. Uses only the standard library (urllib).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def req(url: str, data: bytes | None = None, headers: dict | None = None, method: str | None = None, timeout=300):
    r = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def multipart(path: Path, field: str = "files") -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def analyse(base: str, path: Path) -> dict:
    body, ctype = multipart(path)
    st, _, raw = req(f"{base}/gradio_api/upload", body, {"Content-Type": ctype})
    if st != 200:
        return {"ok": False, "status": st, "error": raw.decode(errors="replace")[:200]}
    server_path = json.loads(raw)[0]
    payload = {"data": [{"path": server_path, "orig_name": path.name, "meta": {"_type": "gradio.FileData"}}]}
    st, _, raw = req(f"{base}/gradio_api/call/analyse", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    if st != 200:
        return {"ok": False, "status": st, "error": raw.decode(errors="replace")[:200]}
    event = json.loads(raw)["event_id"]
    st, _, raw = req(f"{base}/gradio_api/call/analyse/{event}")
    ev = None
    for line in raw.decode().splitlines():
        if line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:") and ev in ("complete", "error"):
            data = line[5:].strip()
            if ev == "complete":
                return json.loads(data)[0]
            return {"ok": False, "status": 500, "error": data}
    return {"ok": False, "status": st, "error": "no complete event"}


def regions_text(res: dict) -> str:
    t = res.get("temporal") or {}
    regs = [r for r in t.get("regions", []) if r["label"] != "NO SPEECH"]
    return ", ".join(f"{r['label']} {r['start_s']:.2f}-{r['end_s']:.2f}s ({100 * r['confidence']:.0f}%)" for r in regs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="API base URL, no trailing slash")
    ap.add_argument("--origin", action="append", default=[], help="an origin that must be allowed by CORS")
    ap.add_argument("--file", action="append", default=[], type=Path, help="audio file to analyse (repeatable)")
    ap.add_argument("--expect", action="append", default=[], help="expected verdict per --file: Real/Fake/any")
    a = ap.parse_args()
    base = a.base.rstrip("/")

    st, _, raw = req(f"{base}/health", timeout=60)
    h = json.loads(raw) if st == 200 else {}
    check(st == 200 and h.get("status") == "ok" and h.get("model_loaded") is True, f"health: {st} {h.get('status')}")
    for k, v in (h.get("weights") or {}).items():
        print(f"     {k}: {v['bytes']:,} bytes, sha256 {v['sha256'][:16]}…, manifest-verified={v.get('verified_against_manifest')}")
    check(bool(h.get("weights")), "health reports the loaded checkpoints")

    for origin in a.origin:
        st, hd, _ = req(f"{base}/gradio_api/call/analyse", method="OPTIONS",
                        headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                 "Access-Control-Request-Headers": "content-type"})
        allow = {k.lower(): v for k, v in hd.items()}.get("access-control-allow-origin")
        check(allow == origin, f"CORS preflight allows {origin} (got {allow!r}, status {st})")
        st, hd, _ = req(f"{base}/health", headers={"Origin": origin})
        allow = {k.lower(): v for k, v in hd.items()}.get("access-control-allow-origin")
        check(allow == origin, f"CORS GET /health allows {origin} (got {allow!r})")
    st, hd, _ = req(f"{base}/gradio_api/call/analyse", method="OPTIONS",
                    headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    allow = {k.lower(): v for k, v in hd.items()}.get("access-control-allow-origin")
    check(allow is None, f"CORS refuses https://evil.example (got {allow!r}, status {st})")

    for i, f in enumerate(a.file):
        t0 = time.time()
        out = analyse(base, f)
        dt = time.time() - t0
        if not out.get("ok"):
            check(False, f"{f.name}: {out}")
            continue
        r = out["result"]
        t = r.get("temporal") or {}
        print(f"     {f.name}: verdict {r['verdict']}, P(fake) {r['p_fake']:.3f}, {r['duration_s']:.1f} s audio, "
              f"{dt:.1f} s round trip; segments: {regions_text(r)}")
        print(f"     speech share: REAL {t.get('pct_of_speech', {}).get('REAL', 0):.0f}% / "
              f"FAKE {t.get('pct_of_speech', {}).get('FAKE', 0):.0f}%; timeline points {len(r.get('timeline') or [])}")
        exp = a.expect[i] if i < len(a.expect) else "any"
        ok = bool(t.get("frames")) and r.get("timeline") and (exp == "any" or r["verdict"] == exp)
        check(bool(ok), f"{f.name}: real inference with segment labels (expected {exp}, got {r['verdict']})")

    junk = Path(__file__).with_name("_smoke_not_audio.wav")
    junk.write_bytes(b"this is not audio at all" * 10)
    try:
        out = analyse(base, junk)
    finally:
        junk.unlink(missing_ok=True)
    check(not out.get("ok") and out.get("status") == 415, f"non-audio upload refused: {out.get('status')} {out.get('error')}")

    print("\nALL CHECKS PASSED" if not FAILS else f"\n{len(FAILS)} CHECK(S) FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
