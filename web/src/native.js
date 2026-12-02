// Android (Capacitor) only: dark status bar and hiding the splash screen once the page is ready.
// In a normal browser Capacitor reports the "web" platform and nothing here runs.
import { Capacitor } from "@capacitor/core";
import { SplashScreen } from "@capacitor/splash-screen";
import { StatusBar, Style } from "@capacitor/status-bar";

export async function initNative() {
  if (!Capacitor.isNativePlatform()) return;
  document.documentElement.classList.add("native");
  try {
    await StatusBar.setStyle({ style: Style.Dark });      // light icons on the dark app background
  } catch { /* older Android: theme colours apply */ }
  // Android 15+ (target SDK 35+) always draws the app edge-to-edge and ignores status bar colours: the page
  // keeps clear of the bars with the --safe-area-inset-* CSS variables Capacitor injects (styles.css).
  try { await SplashScreen.hide({ fadeOutDuration: 250 }); } catch { /* splash already gone */ }
}
