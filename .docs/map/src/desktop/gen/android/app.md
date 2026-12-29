# `src/desktop/gen/android/app`

The Gradle module of the Android app itself: its sources, its build script and its ProGuard rules.

## Parent

- [`src/desktop/gen/android/`](../android.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`src/`](app/src.md)                              | Source folder of the Android app, a native window around the web frontend: manifest, Kotlin code and resources. |
| [`.gitignore`](app/.gitignore.md)                 | Keeps the files Tauri generates into the Android app module out of git. |
| [`build.gradle.kts`](app/build.gradle.kts.md)     | Build script of the Android app: package settings, the Rust library build, dependencies and release signing. |
| [`proguard-rules.pro`](app/proguard-rules.pro.md) | Place for the Android app's own code-shrinking rules; it holds only the commented template. |
