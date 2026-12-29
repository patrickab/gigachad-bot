# `src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app/AppPlugin.kt`

Android side of the app's restart and self-update: checks a manifest, downloads the APK and installs it.

Consumes:
- An update manifest at a given address with `versionCode`, `version` and `url`
- Android's package installer and alarm manager

Provides:
- Plugin commands to restart, to check for a newer build and to install it
- Installs that need no question wait until the app has been away for a minute, because installing ends the app; where Android has to ask, the install is committed at once

Invariants:
- Command names and `manifestUrl` match what `src/desktop/src/android.rs` sends

State:
- The session waiting for the app to be left and the shown activity, in memory of `UpdateInstaller`
- Downloaded APKs in Android's install sessions; leftovers are abandoned once per process and before a new download

Facts:
- An install goes unasked only on Android 12 or later with permission to request installs
- The delayed commit runs by alarm so that it also reaches a frozen or ended app
- An older activity may stop after its successor is shown, so leaving counts only for the shown one
- A failed install after commit is only logged; Android refuses another signing key or an older version

## Directory

- [`src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app/`](../app.md)
