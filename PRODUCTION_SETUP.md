# VoiceGuard production setup: security, limits and configuration

This page covers what the deployed system does to stay safe and honest. For the deployment steps, see
[DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md); for every setting, see [.env.example](.env.example).

## Real inference only

- Both the API on the Space (`deploy/hf-space/app.py`) and the self-hosted API (`api/main.py`) call
  `adfd.service.payload()`. It runs the production analyzer `adfd.single.SingleModelAnalyzer`, which pairs the E7a
  verdict model with the T1 segment model, through the same preprocessing as the local app:
  1. decode, then mix down to mono and resample to 16 kHz;
  2. trim speech for the file windows;
  3. score 4-s windows;
  4. apply E7a's calibration (Platt scaling fitted on dev data);
  5. label each 0.16-s frame with T1's calibrated argmax.
- There are no mock, random or hard-coded predictions anywhere in the request path. The client only displays what the
  API returns.
- At startup the Space hashes each `best.pt` and compares it with `MANIFEST.json` from the weights repo. A mismatch
  stops the model from loading. `/health` reports the SHA-256 of the checkpoints actually loaded, so you can confirm
  they are the trained ones:

  | Checkpoint | Size | SHA-256 |
  |---|---|---|
  | `e7a_wavlm_crnn_s42/best.pt` | 384,915,899 bytes | `0fd3f1868d022bb003a91dc3841c8bf79f46ae260d8749429289f8d5c99b7992` |
  | `t1_wavlm_crnn_temporal_s42/best.pt` | 385,002,915 bytes | `efac149a24cd976d10fa7f1633ba175d68d5d11af5e2292337fd20fffba7952a` |

- The model is loaded **at startup**, not on the first request. If loading fails, the Space stays up and `/health`
  says `"status":"error"` with the reason, so the client can show "Server error" instead of hanging.

## API surface

| Route | Purpose |
|---|---|
| `GET /health` | Readiness: `status` (`ok` / `loading` / `error`), `model_loaded`, device, `zero_gpu`, checkpoint checksums, load time, limits |
| `POST /gradio_api/upload` | Gradio upload (multipart), limited to `VOICEGUARD_MAX_UPLOAD_MB` by Gradio's `max_file_size` |
| `POST /gradio_api/call/analyse` and `GET /gradio_api/call/analyse/{event_id}` | Run one analysis and stream its result as server-sent events. The result is `{"ok": true, "result": {...}}` or `{"ok": false, "status": 4xx/5xx, "error": "message safe to show"}`. |
| `/` | A small Gradio page for testing by hand |

The `result` object has the same shape as `POST /predict` in `api/main.py`:
- `verdict`, `p_fake`, `p_real` and `confidence`
- `timeline`: per-step P(fake) for the chart
- `regions` and `segments`: flagged regions with evidence
- `temporal`: T1's 0.16-s `frames` and `regions`, each with label and confidence, plus `pct_of_speech`
- `trust`, `explanation`, `out_of_distribution`

## CORS

- The Space's FastAPI parent app adds Starlette's `CORSMiddleware` with **exactly** the origins in
  `VOICEGUARD_ALLOWED_ORIGINS`. Gradio's own CORS layer then defers to it.
- Allowed methods are `GET` and `POST`, the only allowed header is `Content-Type`, and credentials are off.
- An origin that isn't listed gets no `Access-Control-Allow-Origin`, and its preflight gets `400`. The smoke test
  checks that `https://evil.example` is refused.
- The usual origins are your site (`https://YOUR-PROJECT.pages.dev`) and the Android app (`https://localhost`).
- CORS only limits **browsers**. A public Space can still be called by scripts; the ZeroGPU per-visitor quota and the
  upload limits are what bound that.

## Upload validation, timeouts and cleanup

| Check | Where |
|---|---|
| Extension is one of `.wav .mp3 .m4a .flac .ogg .aac` | Client (before upload) and server (`adfd.service.check_name`) |
| Size ≤ 20 MB (`VOICEGUARD_MAX_UPLOAD_MB`), not empty | Client; Gradio `max_file_size`; server `check_size`. `api/main.py` reads in 1 MB chunks and stops as soon as the limit is passed. |
| Content really decodes as audio | Server: libsndfile, then FFmpeg (PyAV), then librosa. Anything else gets `415` "Could not read this file as audio". |
| Duration 0.25 s – 180 s (`VOICEGUARD_MAX_SECONDS`) | Client (after a local decode) and server |
| Timeouts | Client: health 10 s, upload 180 s, result 240 s. Space: ZeroGPU call budget 20 s + 0.6 s per audio second (at most 120 s). `api/main.py`: `VOICEGUARD_TIMEOUT_S` (default 120 s), after which the request gets `504`. |
| Concurrency | One analysis at a time (Gradio queue `concurrency_limit=1`, max 16 waiting; `api/main.py` uses a lock), so memory use stays predictable |
| Temp files | The Space deletes Gradio's uploaded temp file as soon as it has been read. Gradio's cache is also swept every 30 min (`delete_cache=(1800, 1800)`). `api/main.py` never writes audio to disk. |
| Logging | Neither server logs audio, file contents or file names. Errors log only the exception class and a short reference id. |

## Error handling

- The server returns plain messages that are safe to show, with no stack traces. Unexpected failures in `api/main.py`
  return `500` "The analysis failed on the server (ref xxxxxxxx)".
- The client turns each failure into a clear message:

  | Failure | What the user sees |
  |---|---|
  | offline | "You are offline" |
  | server unreachable or waking | "Can't reach the analysis server… still waking up" |
  | timeout | "took too long… try a shorter clip" |
  | rejected file (`413`/`415`/`422`) | the server's message |
  | ZeroGPU quota | "The free GPU allowance is used up for now" |
  | server error (`5xx`) | "The server had a problem" |

- **Connection indicator** in the header:
  - Checking (amber)
  - Server online (green)
  - Waking server… (amber, pulsing), during a cold start, with a banner and a seconds counter
  - Server unreachable or Server error (red)
  - You are offline (red)

  Tap it to check again.

## Secrets

- The web bundle contains **no secrets**. Only `VITE_API_BASE_URL`, a public URL, is compiled in.
  `npm run check:prod` scans `web/dist` for local URLs, private IPs, `hf_…` tokens and secret-looking strings.
- The production build fails if `VITE_API_BASE_URL` is missing, isn't `https://`, or points at localhost or a private
  network.
- The page's Content Security Policy allows network calls only to itself and the API origin
  (`connect-src 'self' <API origin>`), and scripts only from itself.
- Hugging Face tokens are used only on your PC (`hf auth login`) and, for private weights, as the Space secret
  `HF_TOKEN`.
- Android signing passwords live in `web/android/keystore.properties` or environment variables. Git ignores them,
  along with `*.jks` and `*.keystore`.

## Resource needs

| | Value |
|---|---|
| Checkpoints | 2 × 385 MB, plus WavLM-Base+ config/weights fetched once from `microsoft/wavlm-base-plus` (about 380 MB) |
| RAM | About 3 GB for both models on CPU. The ZeroGPU host is far above that. |
| Startup on this PC (RTX 3050) | 11.5 s from cached weights to ready, including SHA-256 checks |
| Inference on this PC | Under 1 s for a 2–10 s clip after warm-up; the first call took about 16 s (CUDA warm-up) |

On ZeroGPU each call gets a slice of a large GPU, so timings should be similar or faster. The Space has not been
measured yet because it isn't deployed.

## Running the production API yourself (optional)

The same hardened code can run on any machine:

```powershell
$env:VOICEGUARD_ALLOWED_ORIGINS="https://YOUR-PROJECT.pages.dev,https://localhost"
.venv-torch\Scripts\uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Serve it over HTTPS, for example behind a reverse proxy with a certificate: the client refuses `http://` API URLs in
production builds.
