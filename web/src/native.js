// Android (Capacitor) only: dark status bar and hiding the splash screen once the page is ready.
// In a normal browser Capacitor reports the "web" platform and nothing here runs.
import { Capacitor } from "@capacitor/core";
import { SplashScreen } from "@capacitor/splash-screen";
import { StatusBar, Style } from "@capacitor/status-bar";

export async function initNative() {
  if (!Capacitor.isNativePlatform()) return;
  document.documentElement.classList.add("native");
  try {
    await StatusBar.setStyle({ style: Style.Dark });
    await StatusBar.setBackgroundColor({ color: "#0a0f1a" });
  } catch { /* older Android: theme colours apply */ }
  try { await SplashScreen.hide({ fadeOutDuration: 250 }); } catch { /* splash already gone */ }
}
