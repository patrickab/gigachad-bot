# `src/desktop/gen/android/gradle.properties`

Gradle settings of the Android build: memory, configuration cache and compatibility switches.

Provides:
- The configuration cache is on for every build

Facts:
- `android.proguard.failOnMissingFiles=false` works around missing `consumer-rules.pro` files of an old Tauri plugin template
- `android.builtInKotlin` and `android.newDsl` are off to keep Gradle 9 compatible with current plugins

## Directory

- [`src/desktop/gen/android/`](../android.md)
