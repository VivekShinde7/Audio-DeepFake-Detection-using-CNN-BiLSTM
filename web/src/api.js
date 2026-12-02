// Talks to the VoiceGuard API (the Hugging Face Space, deploy/hf-space/app.py).
//   health()            GET  /health
//   analyse(file, cb)   POST /gradio_api/upload -> POST /gradio_api/call/analyse -> GET .../<event id> (SSE)
// Every request has a timeout; failures become ApiError with a `kind` the UI turns into a friendly message.

export const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").trim().replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(kind, message, status) {
    super(message);
    this.kind = kind;          // offline | unreachable | timeout | rejected | server | quota | cancelled
    this.status = status;
  }
}

const T_HEALTH = 10_000;
const T_UPLOAD = 180_000;
const T_RESULT = 240_000;

function withTimeout(ms, outer) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(new DOMException("timeout", "TimeoutError")), ms);
  const onOuter = () => ctl.abort(new DOMException("cancelled", "AbortError"));
  outer?.addEventListener("abort", onOuter, { once: true });
  return { signal: ctl.signal, done: () => { clearTimeout(timer); outer?.removeEventListener("abort", onOuter); } };
}

function mapFetchError(e, signal) {
  if (signal?.reason?.name === "TimeoutError") return new ApiError("timeout", "The server took too long to answer.");
  if (e?.name === "AbortError") return new ApiError("cancelled", "Cancelled.");
  if (typeof navigator !== "undefined" && navigator.onLine === false)
    return new ApiError("offline", "You are offline. Check your internet connection.");
  // A sleeping or rebuilding Space answers with Hugging Face's own page (no CORS headers): the browser reports a
  // network error. Treat it as "unreachable / waking up".
  return new ApiError("unreachable", "Can't reach the analysis server.");
}

async function request(path, opts = {}, ms = T_HEALTH, outer) {
  if (!API_BASE) throw new ApiError("unreachable", "No API URL is configured in this build.");
  const t = withTimeout(ms, outer);
  try {
    return await fetch(API_BASE + path, { ...opts, signal: t.signal, credentials: "omit", cache: "no-store" });
  } catch (e) {
    throw mapFetchError(e, t.signal);
  } finally {
    t.done();
  }
}

export async function health(outer) {
  const r = await request("/health", {}, T_HEALTH, outer);
  if (!r.ok) throw new ApiError(r.status >= 500 ? "unreachable" : "server", `Health check failed (${r.status}).`, r.status);
  let body;
  try { body = await r.json(); } catch { throw new ApiError("unreachable", "The server is starting."); }
  return body;   // {status: ok|loading|error, model_loaded, weights, limits, ...}
}

function httpError(status, text) {
  let msg = "";
  try { const j = JSON.parse(text); msg = j.detail || j.error || ""; } catch { /* not JSON */ }
  if (status === 413) return new ApiError("rejected", msg || "The file is too large.", status);
  if (status === 415 || status === 422) return new ApiError("rejected", msg || "This file can't be analysed.", status);
  if (status === 429) return new ApiError("quota", "Too many requests right now. Wait a minute and try again.", status);
  if (status >= 500) return new ApiError("server", "The server had a problem. Try again in a moment.", status);
  return new ApiError("server", msg || `Request failed (${status}).`, status);
}

/** Read Gradio's server-sent events until "complete" or "error". */
async function readEvents(resp, onEvent) {
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i);
      buf = buf.slice(i + 2);
      let ev = "message", data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) ev = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      const out = onEvent(ev, data);
      if (out !== undefined) { reader.cancel().catch(() => {}); return out; }
    }
  }
  throw new ApiError("server", "The connection closed before the result arrived. Try again.");
}

/**
 * Upload one file and wait for the analysis.
 * onStage("upload" | "queue" | "analyse", detail?) reports progress; `outer` is an AbortSignal for Cancel.
 * Resolves with the /predict JSON (verdict, p_fake, temporal, timeline, segments, trust, ...).
 */
export async function analyse(file, onStage, outer) {
  onStage("upload");
  const fd = new FormData();
  fd.append("files", file, file.name);
  const up = await request("/gradio_api/upload", { method: "POST", body: fd }, T_UPLOAD, outer);
  if (!up.ok) throw httpError(up.status, await up.text());
  const [path] = await up.json();

  onStage("queue");
  const call = await request("/gradio_api/call/analyse", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data: [{ path, orig_name: file.name, size: file.size, meta: { _type: "gradio.FileData" } }] }),
  }, T_HEALTH * 3, outer);
  if (!call.ok) throw httpError(call.status, await call.text());
  const { event_id } = await call.json();

  const t = withTimeout(T_RESULT, outer);
  let resp;
  try {
    resp = await fetch(`${API_BASE}/gradio_api/call/analyse/${encodeURIComponent(event_id)}`,
      { signal: t.signal, credentials: "omit", cache: "no-store" });
    if (!resp.ok) throw httpError(resp.status, await resp.text());
    onStage("analyse");
    const out = await readEvents(resp, (ev, data) => {
      if (ev === "complete") {
        const arr = JSON.parse(data);
        return arr?.[0] ?? null;
      }
      if (ev === "error") {
        // gr.Error text (ZeroGPU quota, queue full) arrives here; null means an unexpected server failure.
        let msg = null;
        try { msg = JSON.parse(data); } catch { msg = data; }
        const text = typeof msg === "string" && msg && msg !== "null" ? msg : "";
        if (/quota|gpu/i.test(text)) return { ok: false, status: 429, error: text, quota: true };
        return { ok: false, status: 500, error: text || "The analysis failed on the server. Try again." };
      }
      if (ev === "generating" || ev === "heartbeat") onStage("analyse");
      return undefined;
    });
    if (!out) throw new ApiError("server", "The server returned no result.");
    if (!out.ok) {
      if (out.quota) throw new ApiError("quota", `The free GPU allowance is used up for now: ${out.error}`, 429);
      throw httpError(out.status || 500, JSON.stringify({ error: out.error }));
    }
    return out.result;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    throw mapFetchError(e, t.signal);
  } finally {
    t.done();
  }
}
