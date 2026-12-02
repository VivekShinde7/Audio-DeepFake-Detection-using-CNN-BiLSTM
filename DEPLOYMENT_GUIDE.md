# VoiceGuard deployment guide (₹0)

This puts VoiceGuard online as a **public website** and an **Android app**, using free tiers only, with the real
trained model. Nothing here is simulated: every verdict comes from WavLM-Base+ + CNN-BiLSTM-Att (E7a), and every
segment label from the T1 segment model, loaded from your own checkpoints.

- Android build: [ANDROID_SETUP.md](ANDROID_SETUP.md)
- Security, CORS, limits and environment variables: [PRODUCTION_SETUP.md](PRODUCTION_SETUP.md)
- Settings reference: [.env.example](.env.example)

## Architecture

```
 Browser (Cloudflare Pages)                 Hugging Face Space (Gradio SDK, ZeroGPU)        Hugging Face Hub
 ┌──────────────────────────┐   HTTPS     ┌─────────────────────────────────────────┐     ┌───────────────────┐
 │ web/ (static, Vite)      │──────────▶ │ deploy/hf-space/app.py                   │◀────│ model repo        │
 │ upload, status, verdict, │  /health    │  FastAPI: /health, strict CORS           │ at  │ e7a .../best.pt   │
 │ waveform + segments,     │  /gradio_api│  Gradio: /gradio_api/call/analyse        │start│ t1  .../best.pt   │
 │ chart, segment playback  │  /call/...  │  adfd.single (E7a) + adfd.temporal (T1)  │     │ MANIFEST.json     │
 └──────────────────────────┘             │  @spaces.GPU -> GPU only while analysing │     │ (SHA-256)         │
 Android app (Capacitor) = same web/ bundle └─────────────────────────────────────────┘     └───────────────────┘
```

| Piece | Provider | Why |
|---|---|---|
| Inference API | **Hugging Face Space, ZeroGPU** (Gradio SDK) | Since 2026, HF says Gradio and Docker Spaces "require a paid plan", except that free accounts "can still host up to 2 Gradio Spaces running on ZeroGPU" ([Spaces overview](https://huggingface.co/docs/hub/spaces-overview)). The two WavLM models need about 3 GB of RAM, which rules out the other free hosts checked (Streamlit Community Cloud gives about 2.7 GB with throttled CPU). |
| Weights (2 × 385 MB) | **Hugging Face Hub** model repo | Free, with no practical file-size limit (500 GB per file, [storage limits](https://huggingface.co/docs/hub/storage-limits)). They are kept out of git (GitHub's file limit is 100 MB). |
| Website | **Cloudflare Pages** | Free static hosting, 500 builds/month, 25 MiB per file ([Pages limits](https://developers.cloudflare.com/pages/platform/limits/)). The bundle is about 45 KB. Vercel Hobby works the same way (see the end of this guide). |
| Android | **Capacitor 8** around the same `web/` bundle | One codebase: the APK ships the built page and calls the same HTTPS API. |
| Database | none | Nothing is stored. Each analysis is stateless, so Supabase is not needed. |

The full Streamlit workstation (`streamlit run app.py`: Compare, Batch, History, Results, the forensic panels) stays
the local research app. It needs the models in-process and about 3 GB of RAM, so it is not hosted.

## What you need (all free)

1. **A Hugging Face account** with a **verified email**. To host a ZeroGPU Space, HF requires the account to be
   **older than 30 days** ([ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu)). If your account is
   newer, create it now and come back once it is old enough.
2. **A Hugging Face access token** with **Write** permission: huggingface.co → Settings → Access Tokens → *Create new
   token* → *Write*. It is used only on your PC, for uploading. Never put it in `web/` or in git.
3. **A Cloudflare account** (dash.cloudflare.com, free plan) for the website.
4. **This repo pushed to GitHub**, if you want Cloudflare to build automatically on every push. Uploading the files by
   hand also works (step 5b).

Run everything below in PowerShell from the repository root, `G:\Audio-DeepFake-Detection-using-CNN-BiLSTM-main`.

## Step 1: log in to Hugging Face on this PC

```powershell
.venv-torch\Scripts\hf auth login
```

Paste the **Write** token when asked. Answer **n** to "Add token as git credential?".

## Step 2: upload the trained weights to a model repo

```powershell
.venv-torch\Scripts\python scripts\deploy\upload_weights.py --repo YOUR-HF-USERNAME/voiceguard-weights
```

This uploads about 770 MB. It sends the two checkpoints, their calibration files and `MANIFEST.json`, which holds the
SHA-256 of each `best.pt`. The Space refuses any checkpoint whose checksum differs.

The repo is public by default. To keep the weights private, add `--private` and then do step 3.4.

## Step 3: create the Space (in the browser, once)

1. Open https://huggingface.co/new-space
2. Fill in the form:
   - Owner: you
   - Space name: `voiceguard-api`
   - SDK: **Gradio**
   - Hardware: **ZeroGPU**
   - Visibility: **Public**

   Click *Create Space*. Free accounts can't choose ZeroGPU through the API, which is why this step is manual.
3. In the Space, go to **Settings → Variables and secrets** and add two **Variables**:
   - `VOICEGUARD_WEIGHTS_REPO` = `YOUR-HF-USERNAME/voiceguard-weights`
   - `VOICEGUARD_ALLOWED_ORIGINS` = `https://localhost` for now. After step 5, change it to
     `https://YOUR-PROJECT.pages.dev,https://localhost`.
4. Only if the weights repo is private: add a **Secret** `HF_TOKEN` holding a **Read** token.

## Step 4: push the API code to the Space

```powershell
.venv-torch\Scripts\python scripts\deploy\push_space.py --space YOUR-HF-USERNAME/voiceguard-api
```

This assembles `build\hf-space\` and uploads it:
- `app.py`, `requirements.txt` and the Space `README.md`
- the `adfd` package
- the trust and forensics JSON files

The Space then builds, which takes about 5–10 minutes the first time. Watch it at
`https://huggingface.co/spaces/YOUR-HF-USERNAME/voiceguard-api?logs=build`.

The **API base URL** is the Space's direct URL:
`https://YOUR-HF-USERNAME-voiceguard-api.hf.space`. To build it, lower-case your username and the Space name and join
them with `-`. The script prints it, and the Space page shows it under *⋮ → Embed this Space → Direct URL*.

Check it:

```powershell
curl.exe https://YOUR-HF-USERNAME-voiceguard-api.hf.space/health
```

Expect `"status":"ok","model_loaded":true`, plus `weights` showing each checkpoint's SHA-256 with
`verified_against_manifest: true`.

Then run the full end-to-end check. It covers health, CORS, a real REAL/FAKE/mixed analysis and a non-audio rejection:

```powershell
.venv-torch\Scripts\python scripts\deploy\smoke_test.py --base https://YOUR-HF-USERNAME-voiceguard-api.hf.space --origin https://localhost --file path\to\real.flac --expect Real --file path\to\fake.flac --expect Fake --file path\to\mixed.wav
```

## Step 5: publish the website on Cloudflare Pages

### 5a. Automatic builds from GitHub (recommended)

First push this branch to GitHub. Then:

1. Go to dash.cloudflare.com → **Workers & Pages** → **Create** → **Pages** → **Connect to Git**, and pick the repository.
2. Build settings:
   - Framework preset: **None** (or Vite)
   - Root directory: **`web`**
   - Build command: **`npm run build`**
   - Build output directory: **`dist`**
3. Under **Environment variables (Production)**, add:
   - `VITE_API_BASE_URL` = `https://YOUR-HF-USERNAME-voiceguard-api.hf.space`
   - `NODE_VERSION` = `22`. The build needs Node 22 or newer. If Cloudflare ignores this variable, add a file
     `web/.nvmrc` containing `22`.
4. Click *Save and Deploy*. The site appears at `https://YOUR-PROJECT.pages.dev`.

### 5b. Upload the built files from this PC (no GitHub needed)

```powershell
Set-Content -Path web\.env.production -Value "VITE_API_BASE_URL=https://YOUR-HF-USERNAME-voiceguard-api.hf.space" -Encoding ascii
npm --prefix web run build
npm --prefix web run check:prod
npx --yes wrangler pages deploy web\dist --project-name voiceguard
```

`wrangler` opens a browser to log in to Cloudflare the first time.

### 5c. Allow the website in CORS

In the Space's **Settings → Variables**, set:

`VOICEGUARD_ALLOWED_ORIGINS` = `https://YOUR-PROJECT.pages.dev,https://localhost`

Use the exact origin: `https`, no trailing slash. Add any custom domain too. The Space restarts on its own.

## Step 6: Android

Follow [ANDROID_SETUP.md](ANDROID_SETUP.md). Build with the same `VITE_API_BASE_URL`.

## Redeploying

| What changed | Do this |
|---|---|
| Python inference code (`src/adfd`, `deploy/hf-space/app.py`) | `.venv-torch\Scripts\python scripts\deploy\push_space.py --space YOUR-HF-USERNAME/voiceguard-api` |
| Retrained weights | `upload_weights.py --repo ...` again, then **Settings → Factory rebuild** in the Space so it downloads them again |
| Website (`web/`) | Push to GitHub (Cloudflare rebuilds), or repeat 5b |
| API URL changed | Update `VITE_API_BASE_URL` in Cloudflare, rebuild the site, rebuild the APK |
| CORS origins | Edit `VOICEGUARD_ALLOWED_ORIGINS` in the Space settings |

## Free-tier limits that matter

| Limit | Value | Effect on VoiceGuard |
|---|---|---|
| ZeroGPU daily GPU time per visitor | 2 min without an HF login, 5 min with a free account, 40 min with PRO; resets 24 h after first use ([ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)) | A 10-s clip uses a few seconds of GPU, so a visitor gets dozens of analyses a day. When the quota runs out, the app shows "The free GPU allowance is used up". |
| ZeroGPU Spaces per free account | 2 | VoiceGuard uses 1. |
| ZeroGPU account requirement | Verified email, account older than 30 days | You can't create the Space before that. |
| Sleep | Free Spaces sleep after inactivity (HF documents 48 h for free hardware) and wake on the next visit ([hardware docs](https://huggingface.co/docs/hub/spaces-gpus)) | The first visitor after a sleep waits through start-up: the weights download, then the model loads. The app shows "Waking up the analysis server…" and keeps polling. |
| Per-call GPU duration | 60 s by default. `app.py` asks for 20 s + 0.6 s per audio second, at most 120 s | Combined with the 180-s audio cap. |
| Upload limits (ours) | 20 MB, 180 s of audio | Enforced in the browser and again on the server. |
| Cloudflare Pages | 500 builds/month, 20,000 files, 25 MiB per file ([limits](https://developers.cloudflare.com/pages/platform/limits/)) | Far above what VoiceGuard needs. |
| HF public storage | "Best-effort" for free users beyond the first few GB ([storage limits](https://huggingface.co/docs/hub/storage-limits)) | The weights are about 770 MB. |

Not verified from official pages:
- whether Cloudflare's free plan asks for a card;
- Cloudflare's bandwidth caps for static files;
- whether ZeroGPU quota is counted per IP for anonymous API calls.

Check these yourself if they matter to you.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Space build log shows `Could not find a version that satisfies torch==2.11.0` | ZeroGPU supports torch 2.8–2.13. Change the pin in `deploy/hf-space/requirements.txt` to a listed version and push again. |
| `/health` shows `"status":"error"` and `weights missing and VOICEGUARD_WEIGHTS_REPO is not set` | Add the Space variable (step 3.3). |
| `/health` error `401` / `Repository Not Found` | The weights repo is private and there is no valid `HF_TOKEN` secret, or the repo name is wrong. |
| `checksum mismatch` | The upload was interrupted. Run `upload_weights.py` again, then Factory rebuild. |
| The website says "Waking up…" forever | Open the Space page in a browser. If it shows *Paused* or a build error, fix that first. A free Space can also be stopped when your 2-Space ZeroGPU allowance is in use elsewhere. |
| Browser console shows a CORS error on `/health` | `VOICEGUARD_ALLOWED_ORIGINS` doesn't contain the exact page origin. Copy it from the address bar: scheme + host, no path, no trailing slash. |
| `npm run build` fails with `VITE_API_BASE_URL must be the public HTTPS API URL` | Set the variable in Cloudflare, or in `web/.env.production` for local builds. Local or `http://` URLs are refused on purpose. |
| "The free GPU allowance is used up" | The visitor's ZeroGPU daily quota is exhausted. Wait, or sign in to HF in the same browser for 5 min a day. |
| An analysis times out on a long clip | Trim it, or lower `VOICEGUARD_MAX_SECONDS` so users are told before uploading. |

## Alternative: Vercel instead of Cloudflare Pages

1. vercel.com → *Add New Project* → import the GitHub repo.
2. Root Directory: `web`, Framework: **Vite**, Build: `npm run build`, Output: `dist`.
3. Environment variable `VITE_API_BASE_URL`.
4. Add the resulting `https://...vercel.app` origin to `VOICEGUARD_ALLOWED_ORIGINS`.

Hobby includes 100 GB/month of Fast Data Transfer and 100 deployments/day ([Vercel Hobby](https://vercel.com/docs/plans/hobby)).
