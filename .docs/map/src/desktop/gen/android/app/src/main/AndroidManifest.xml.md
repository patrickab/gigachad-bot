# `src/desktop/gen/android/app/src/main/AndroidManifest.xml`

Android manifest of the app: its permissions, its one screen, the update receiver and file sharing.
Entry: What Android launches and allows the app to do

Consumes:
- The `usesCleartextTraffic` placeholder set per build type
- The icon, name, theme and file path resources

Provides:
- Internet, microphone (voice input, not required hardware) and self-update permissions
- `MainActivity` as the single-instance launcher screen
- The private receiver `UpdateInstaller` and a private file provider

Facts:
- `configChanges` keeps the screen from being recreated on rotation, keyboard, size, locale and theme changes

## Directory

- [`src/desktop/gen/android/app/src/main/`](../main.md)
