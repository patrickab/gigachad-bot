# `src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app/MainActivity.kt`

The Android app's one screen: draws edge to edge and keeps the page above the keyboard.
Entry: The screen Android starts when the app is opened

Consumes:
- Tauri's activity, which holds the web view

Provides:
- A window padded by the keyboard's height
- Light system bar icons whatever the system theme

Facts:
- While the keyboard shows, the page gets no keyboard or bottom bar insets, or newer web views would make room for it a second time

## Directory

- [`src/desktop/gen/android/app/src/main/java/dev/gigachadbot/app/`](../app.md)
