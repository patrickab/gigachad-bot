# `src/desktop/gen/android/buildSrc/src/main/java/dev/gigachadbot/app/kotlin`

Kotlin code of the Android app's Gradle build: a plugin for Rust and a build task.

## Parent

- [`src/desktop/gen/android/buildSrc/src/main/java/dev/gigachadbot/app/`](../app.md)

## Contents

| Name                                       | Description |
| ------------------------------------------ | --- |
| [`BuildTask.kt`](kotlin/BuildTask.kt.md)   | Gradle task that compiles the Rust library for one Android target through the Tauri CLI. |
| [`RustPlugin.kt`](kotlin/RustPlugin.kt.md) | Gradle plugin that adds one build variant per processor type and runs the Rust build before packaging. |
