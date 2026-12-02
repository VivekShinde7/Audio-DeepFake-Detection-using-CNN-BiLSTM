// Render the VoiceGuard mark (ui/assets/mark.svg, copied to public/mark.svg) into the source images
// @capacitor/assets needs: assets/icon-only.png, icon-foreground.png, icon-background.png, splash.png, splash-dark.png.
//   node scripts/make-icon.mjs      (run by `npm run android:assets`)
import { mkdirSync } from "node:fs";
import sharp from "sharp";

const BG = "#0a0f1a";
const bars = `<path d="M8 17v-2M12 20v-8M16 23V9M20 19v-6M24 17v-2" stroke="#22d3ee" stroke-width="2.2" stroke-linecap="round"/>`;
const tile = `<rect x="1" y="1" width="30" height="30" rx="8" fill="#0f1a2b" stroke="#22d3ee" stroke-opacity=".45"/>`;
const svg = (size, inner, bg, scale = 1) => Buffer.from(
  `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 32 32">` +
  (bg ? `<rect width="32" height="32" fill="${bg}"/>` : "") +
  `<g transform="translate(${16 - 16 * scale} ${16 - 16 * scale}) scale(${scale})">${inner}</g></svg>`);

mkdirSync("assets", { recursive: true });
await sharp(svg(1024, tile + bars, BG, 0.86)).png().toFile("assets/icon-only.png");
await sharp(svg(1024, bars, null, 0.62)).png().toFile("assets/icon-foreground.png");   // adaptive icon safe zone
await sharp(svg(1024, "", BG)).png().toFile("assets/icon-background.png");
const splash = Buffer.from(
  `<svg xmlns="http://www.w3.org/2000/svg" width="2732" height="2732" viewBox="0 0 2732 2732">` +
  `<rect width="2732" height="2732" fill="${BG}"/><g transform="translate(1166 1066) scale(12.5)">${tile}${bars}</g>` +
  `<text x="1366" y="1590" text-anchor="middle" fill="#e6ebf2" font-family="Segoe UI,Roboto,Arial,sans-serif" font-size="120" font-weight="700">VoiceGuard</text></svg>`);
await sharp(splash).png().toFile("assets/splash.png");
await sharp(splash).png().toFile("assets/splash-dark.png");
console.log("wrote assets/icon-only.png, icon-foreground.png, icon-background.png, splash.png, splash-dark.png");
