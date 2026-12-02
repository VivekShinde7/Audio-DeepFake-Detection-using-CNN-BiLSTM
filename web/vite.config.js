// VoiceGuard client build.
//   VITE_API_BASE_URL  the VoiceGuard API (the Hugging Face Space), e.g. https://<user>-voiceguard-api.hf.space.
//                      Optional: the Android app runs the model on the phone (src/local.js) and never calls it.
// A production build refuses a non-HTTPS or localhost API URL, so a local address can never ship to the website
// or the APK. `vite` (dev server) accepts http://localhost for local testing.
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, process.cwd(), "VITE_");
  const api = (env.VITE_API_BASE_URL || "").trim().replace(/\/+$/, "");
  if (command === "build" && api) {
    let u;
    try { u = new URL(api); } catch { u = null; }
    const local = u && /^(localhost|127\.|0\.0\.0\.0|\[::1\]|10\.|192\.168\.)/.test(u.hostname);
    if (!u || u.protocol !== "https:" || local) {
      throw new Error(
        `VITE_API_BASE_URL must be the public HTTPS API URL for a production build (got "${api}"), or unset for an ` +
        "on-device-only build. " +
        "Set it in web/.env.production or the hosting provider's environment variables; see DEPLOYMENT_GUIDE.md.");
    }
  }
  const apiOrigin = api ? new URL(api).origin : "";
  return {
    base: "./",                       // relative asset paths: works on Pages/Vercel and inside the Capacitor APK
    build: { target: "es2020", sourcemap: false, assetsInlineLimit: 0 },
    server: { port: 5173, strictPort: true },
    preview: { port: 4173, strictPort: true },
    plugins: [{
      name: "voiceguard-csp",
      transformIndexHtml: (html) => html.replaceAll("%API_ORIGIN%", apiOrigin),
    }],
  };
});
