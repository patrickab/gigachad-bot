# `src/desktop/gen/android/buildSrc/src/main/java/dev/gigachadbot/app/kotlin/RustPlugin.kt`

Gradle plugin that adds one build variant per processor type and runs the Rust build before packaging.

Consumes:
- `BuildTask` and the `rootDirRel` setting of the app's build script
- Optional Gradle properties `abiList`, `archList` and `targetList`

Provides:
- Product flavors `universal`, `arm64`, `arm`, `x86` and `x86_64`
- Rust build tasks that the native library merge tasks depend on, per architecture and profile

Facts:
- `targetList` and `archList` are paired by position: overriding one alone can pair a target with the wrong architecture
- `archList` renames only the build tasks, the flavors always come from the built-in list

## Directory

- [`src/desktop/gen/android/buildSrc/src/main/java/dev/gigachadbot/app/kotlin/`](../kotlin.md)
