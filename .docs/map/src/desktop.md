# `src/desktop`

The app for Linux, Windows and Android: a native window around the web frontend, with notifications and self-updates.

Built with Tauri, a toolkit for native apps that show web pages, it ships the exported web frontend and leaves the app's behaviour to it, apart from choosing what the window loads and checking for and installing updates. The build takes the frontend's static export, which must exist beforehand, and packs it as a `.deb` and an AppImage on Linux, an installer on Windows and an APK on Android, where the window opens the phone UI. At start the program in `src/` opens the window itself, because the first page depends on a stored choice: the bundled frontend or, on desktop systems, the page of a server the owner entered. A page can call a native function only where it was granted: in `capabilities/` for the bundled page, at runtime for a server's page. The AppImage, the Windows app and the APK update themselves from a rolling GitHub release with builds signed by the app's keys; `gen/android/` holds the Android project, whose Kotlin code restarts the app and installs its updates.

## Where to change

- Let the web page call a new native function: `src/desktop/build.rs`, `src/desktop/capabilities/default.json`, `src/desktop/src/dev_mode.rs`, `src/desktop/src/lib.rs`
- Change the window, the packages or where one system's updates come from: `src/desktop/tauri.android.conf.json`, `src/desktop/tauri.conf.json`, `src/desktop/tauri.windows.conf.json`
- Change how Android installs an update: `src/desktop/gen/android`
- Move to another Rust or Tauri version: `src/desktop/Cargo.toml`, `src/desktop/mise.toml`

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`capabilities/`](desktop/capabilities.md)                      | Permissions of the Linux desktop app: which native functions its own bundled page may call. |
| [`gen/`](desktop/gen.md)                                        | Holds the Gradle project that builds the app's Android version, a native window around the web frontend. |
| [`src/`](desktop/src.md)                                        | The native program of the app for Linux, Windows and Android: one window around the web frontend, with app updates. |
| [`.gitignore`](desktop/.gitignore.md)                           | Keeps the desktop app's build output and generated Tauri schemas and permissions out of git. |
| [`Cargo.toml`](desktop/Cargo.toml.md)                           | Rust package manifest of the app for Linux, Windows and Android: Tauri, its plugins and the release profile. |
| [`build-appimage.sh`](desktop/build-appimage.sh.md)             | Builds the Linux AppImage of the app with the media plugins its web view needs. |
| [`build.rs`](desktop/build.rs.md)                               | Build step of the Tauri app: embeds its configuration and puts its own commands under access control. |
| [`mise.toml`](desktop/mise.toml.md)                             | Pins the tool versions the app is built with: Rust, the Tauri CLI and patchelf. |
| [`tauri.android.conf.json`](desktop/tauri.android.conf.json.md) | Android's settings of the app: it opens on the phone UI and takes updates from its own release file. |
| [`tauri.conf.json`](desktop/tauri.conf.json.md)                 | Main configuration of the app: its window, bundled frontend, update source and Linux packages. |
| [`tauri.windows.conf.json`](desktop/tauri.windows.conf.json.md) | Windows settings of the app: a per-user installer and its own update release file. |

## Entry points

- [`src/desktop/build-appimage.sh`](desktop/build-appimage.sh.md) — Script that builds the AppImage: `build-appimage.sh <tauri CLI command>`
