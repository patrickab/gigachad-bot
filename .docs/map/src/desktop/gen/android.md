# `src/desktop/gen/android`

The Gradle project that builds the Android app, a native window around the web frontend.

## Parent

- [`src/desktop/gen/`](../gen.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`app/`](android/app.md)                            | The Gradle module of the Android app itself: its sources, its build script and its ProGuard rules. |
| [`buildSrc/`](android/buildSrc.md)                  | The Android app's own Gradle build code, written in Kotlin: a plugin for Rust and a build task. |
| [`gradle/`](android/gradle.md)                      | Holds the Gradle wrapper of the Android app's build: the wrapper's Java archive and its settings. |
| [`.editorconfig`](android/.editorconfig.md)         | Editor formatting rules for the Android project's files. |
| [`.gitignore`](android/.gitignore.md)               | Keeps the Android project's build output, IDE state, key files and Tauri-generated settings out of git. |
| [`build.gradle.kts`](android/build.gradle.kts.md)   | Top-level Gradle build of the Android app: pins the Android and Kotlin build plugins and the repositories. |
| [`gradle.properties`](android/gradle.properties.md) | Gradle settings of the Android build: memory, configuration cache and compatibility switches. |
| [`gradlew`](android/gradlew.md)                     | Gradle's standard launch script for Linux and macOS, which runs the Android build with the pinned Gradle. |
| [`gradlew.bat`](android/gradlew.bat.md)             | Gradle's standard launch script for Windows, which runs the Android build with the pinned Gradle. |
| [`settings.gradle`](android/settings.gradle.md)     | Names the modules of the Android Gradle build: the app and those Tauri adds. |

## Entry points

- [`src/desktop/gen/android/gradlew`](android/gradlew.md) — Command-line start of the Android Gradle build
- [`src/desktop/gen/android/gradlew.bat`](android/gradlew.bat.md) — Command-line start of the Android Gradle build on Windows
