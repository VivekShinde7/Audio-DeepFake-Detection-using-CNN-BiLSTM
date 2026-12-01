# VoiceGuard Android app (Capacitor)

The APK wraps the same static client as the website (`web/`) with Capacitor 8 and calls the HTTPS API on the
Hugging Face Space. Analysis happens on the server with the real model; the phone only uploads and displays.

| Setting | Value |
|---|---|
| App name | VoiceGuard |
| Package ID | `com.voiceguard.app` |
| Min / target SDK | 24 (Android 7.0) / 36 |
| Permissions | `INTERNET` only. `RECORD_AUDIO` and storage permissions are explicitly removed (`tools:node="remove"`). |
| File input | System file picker (`<input type="file">` through Capacitor's WebView chooser): WAV, MP3, M4A, FLAC, OGG, AAC |
| Network | HTTPS only: `usesCleartextTraffic="false"`, a network security config trusting system CAs only, and `android.allowMixedContent=false` |
| Theme | Dark only (navy `#0a0f1a`, cyan accent); dark status and navigation bars; Android 12+ splash API |
| Page origin inside the app | `https://localhost` (Capacitor `androidScheme: https`). This origin must be in the Space's `VOICEGUARD_ALLOWED_ORIGINS`. |

Files: `web/capacitor.config.json`, `web/android/` (the native project), `web/scripts/make-icon.mjs` (icon and splash
source images).

## 1. Tools (one time)

This PC already has these:
- Node 22
- JDK 24 (`C:\Program Files\Java\jdk-24`)
- the Android SDK at `%LOCALAPPDATA%\Android\Sdk` with platform 36 and build-tools 36

On another PC, install:
- **Node.js 22 LTS** or newer
- **Android Studio**. It installs the SDK and a JDK. Open *SDK Manager* and install *Android SDK Platform 36*,
  *Build-Tools 36* and *Platform-Tools*.
- **JDK 21 or newer**. Android Studio's bundled one works:
  `$env:JAVA_HOME="C:\Program Files\Android\Android Studio\jbr"`

Point Gradle at the SDK if `ANDROID_HOME` isn't set:

```powershell
$env:ANDROID_HOME="$env:LOCALAPPDATA\Android\Sdk"
```

## 2. Set the production API URL

```powershell
Set-Content -Path web\.env.production -Value "VITE_API_BASE_URL=https://YOUR-HF-USERNAME-voiceguard-api.hf.space" -Encoding ascii
```

The build refuses `http://`, `localhost` and private-network URLs, so an APK can never point at your PC.

## 3. Build a debug APK

```powershell
npm --prefix web install
npm --prefix web run build
npm --prefix web run check:prod
npx --prefix web cap sync android
```

```powershell
cd web\android
.\gradlew.bat assembleDebug
cd ..\..
```

Output: `web\android\app\build\outputs\apk\debug\app-debug.apk`

The first build downloads Gradle 8.14.3 and the Android libraries, which takes a few minutes. Later builds take
seconds.

## 4. Build a signed release APK

Create a signing key once. Keep the `.jks` file and its passwords **outside the repo and backed up**: if you lose
them, you can't publish updates to the same app.

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\voiceguard-keys"
```

```powershell
keytool -genkeypair -v -keystore "$env:USERPROFILE\voiceguard-keys\voiceguard-release.jks" -alias voiceguard -keyalg RSA -keysize 2048 -validity 10000
```

Create `web\android\keystore.properties`. Git ignores it.

```
storeFile=C:/Users/YOU/voiceguard-keys/voiceguard-release.jks
storePassword=YOUR-STORE-PASSWORD
keyAlias=voiceguard
keyPassword=YOUR-KEY-PASSWORD
```

Then build:

```powershell
cd web\android
.\gradlew.bat assembleRelease
cd ..\..
```

Output: `web\android\app\build\outputs\apk\release\app-release.apk`

Without `keystore.properties`, Gradle produces an **unsigned** `app-release-unsigned.apk` instead, which can't be
installed.

For CI, the environment variables `VOICEGUARD_KEYSTORE`, `VOICEGUARD_STORE_PASSWORD`, `VOICEGUARD_KEY_ALIAS` and
`VOICEGUARD_KEY_PASSWORD` replace the file.

## 5. Install the APK

**On a phone over USB:**
1. Enable *Developer options → USB debugging*.
2. Connect the phone and run:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" install -r web\android\app\build\outputs\apk\debug\app-debug.apk
```

**Without a cable:** copy the APK to the phone (Google Drive, USB or e-mail), open it, and allow *Install unknown
apps* for that app when Android asks.

**On an emulator:** in Android Studio, *Device Manager → Create device* (any Pixel, system image API 34+). Start it,
then run the same `adb install` command.

## 6. Change the icon or splash screen

The icon and splash come from the VoiceGuard mark (`web/public/mark.svg`). To regenerate every density:

```powershell
npm --prefix web run android:assets
```

## 7. Updating the app

After any change in `web/` or a new API URL:
1. `npm --prefix web run build`
2. `npx --prefix web cap sync android`
3. `gradlew assembleDebug` or `assembleRelease`

Raise `versionCode` and `versionName` in `web/android/app/build.gradle` for every release you hand out.

## Behaviour on the phone

- **Cold start:** the status pill shows "Waking server…" and a banner explains that the free server takes 1–3 min
  to start. You can pick a file meanwhile; *Analyse* waits for the server and then continues.
- **No internet:** "You are offline". The status updates by itself when the connection returns.
- **Large files:** files over 20 MB or 180 s are refused **before** uploading, with a clear message. The server
  enforces the same limits.
- **Timeouts:** uploads time out after 3 min and results after 4 min, with a message to try again or use a shorter
  clip.
- **Microphone:** never used. VoiceGuard analyses files you choose.

## Troubleshooting

| Problem | Fix |
|---|---|
| `SDK location not found` | Set `ANDROID_HOME`, or create `web\android\local.properties` containing `sdk.dir=C\:\\Users\\YOU\\AppData\\Local\\Android\\Sdk` |
| `Unsupported class file major version` | Gradle is running on a JDK it doesn't support. Use JDK 21: `$env:JAVA_HOME="C:\Program Files\Android\Android Studio\jbr"` |
| `@capacitor/cli` warns about Node | Capacitor 8 needs Node ≥ 22. Capacitor 9 needs Node ≥ 24, which is why this project pins 8. |
| The app shows "Server unreachable" while the website works | `https://localhost` is missing from `VOICEGUARD_ALLOWED_ORIGINS`, or the APK was built with a different `VITE_API_BASE_URL`. |
| The file picker greys out a file | Some file managers hide types they don't recognise. Choose *Browse* / *Files* in the picker, or rename the file with its real extension. |
| `INSTALL_FAILED_UPDATE_INCOMPATIBLE` | A build signed with a different key is installed. Uninstall it first: `adb uninstall com.voiceguard.app` |
