# `src/desktop/gen/android/app/src/main`

Main sources of the Android app: its manifest, Kotlin code and Android resources such as icon, themes and layout.

This is the Android side of the app, which is a native window around the web frontend. The Kotlin code covers what the app needs from Android itself: its one screen, restarting and installing its own updates.

## Where to change

- How the screen draws edge to edge or keeps the page above the on-screen keyboard: `src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app/MainActivity.kt`
- Restarting the app or installing its own updates on Android: `src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app/AppPlugin.kt`

## Parent

- [`src/desktop/gen/android/app/src/`](../src.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`java/`](main/java.md)                              | Source root of the Android app's Kotlin code: its screen, restarting the app and installing its own updates. |
| [`res/`](main/res.md)                                | Android resources of the app: its screen layout, colours, texts, themes, launcher icon and list of file paths. |
| [`AndroidManifest.xml`](main/AndroidManifest.xml.md) | Android manifest of the app: its permissions, its one screen, the update receiver and file sharing. |

## Entry points

- [`src/desktop/gen/android/app/src/main/AndroidManifest.xml`](main/AndroidManifest.xml.md) — What Android launches and allows the app to do
