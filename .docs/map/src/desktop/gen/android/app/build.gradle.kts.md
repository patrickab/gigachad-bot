# `src/desktop/gen/android/app/build.gradle.kts`

Build script of the Android app: package settings, the Rust library build, dependencies and release signing.

Consumes:
- The `rust` Gradle plugin from `buildSrc`, with `src/desktop` as the Rust project
- Generated `tauri.build.gradle.kts` and, when present, `tauri.properties` for the version code and name
- `ANDROID_KEYSTORE_BASE64` and `ANDROID_KEYSTORE_PASSWORD` from the environment

Provides:
- Debug and release APKs of `dev.gigachadbot.app`
- Release APKs signed with the key alias `gigachad-bot` when the keystore variable is set

Invariants:
- Updates install only over an APK signed with the same key and with a lower version code

Facts:
- Without the keystore variable the release APK stays unsigned, which Android does not install
- The keystore is written by a task, not while the script runs, because a build from the configuration cache does not run the script again
- Cleartext HTTP is allowed in debug builds only
- Native libraries are compressed in the APK because the frontend lies uncompressed in the library and download size counts
- Without `tauri.properties` the version code is 1

## Directory

- [`src/desktop/gen/android/app/`](../app.md)
