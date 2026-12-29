# `src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app`

Kotlin code of the Android app: its one screen, restarting the app and installing its own updates.

This is where the app handles what it needs from Android itself. Its screen draws edge to edge and keeps the page it shows above the on-screen keyboard.

## Parent

- [`src/desktop/gen/android/app/src/main/java/dev/gigachadbot/`](../gigachadbot.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`AppPlugin.kt`](app/AppPlugin.kt.md)       | Android side of the app's restart and self-update: checks a manifest, downloads the APK and installs it. |
| [`MainActivity.kt`](app/MainActivity.kt.md) | The Android app's one screen: draws edge to edge and keeps the page above the keyboard. |

## Entry points

- [`src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app/MainActivity.kt`](app/MainActivity.kt.md) — The screen Android starts when the app is opened
