# `src/desktop/tauri.android.conf.json`

Android's settings of the app: it opens on the phone UI and takes updates from its own release file.

Consumes:
- `latest-android.json` of the `desktop-latest` GitHub release

Provides:
- The Android app's identifier, main window and minimum Android version (API 26)

Facts:
- The window's first page is `m`, the phone UI
- The identifier `dev.gigachadbot.app` differs from the desktop one and matches the Gradle project's `applicationId`

## Directory

- [`src/desktop/`](../desktop.md)
