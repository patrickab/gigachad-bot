# `src/desktop/gen/android/buildSrc/src/main/java/dev/gigachadbot/app/kotlin/BuildTask.kt`

Gradle task that compiles the Rust library for one Android target through the Tauri CLI.

Consumes:
- `cargo tauri android android-studio-script`, run in the Rust project folder with the target and build profile

Provides:
- A build failure when the command exits with an error

Facts:
- On Windows a failed call is retried as `cargo.exe`, `cargo.cmd` and `cargo.bat`

## Directory

- [`src/desktop/gen/android/buildSrc/src/main/java/dev/gigachadbot/app/kotlin/`](../kotlin.md)
