# `src/desktop/gen/android/buildSrc/build.gradle.kts`

Builds the Android project's own Gradle code and registers its Rust plugin.

Consumes:
- The Android Gradle plugin, in the version the top-level build also declares

Provides:
- The plugin id `rust`, implemented by `RustPlugin`

## Directory

- [`src/desktop/gen/android/buildSrc/`](../buildSrc.md)
