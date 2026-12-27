# `src/desktop`

The Linux desktop app: a native window around the web frontend, with notifications and self-updates.

Built with Tauri, a toolkit for native apps that show web pages, it ships the exported web frontend and leaves the app's behaviour to it, apart from choosing what the window loads and checking for and installing updates.

The build takes the frontend's static export, which must exist beforehand, and packs it as a `.deb` and an AppImage. At start the program in `src/` opens the window itself, because the first page depends on a stored choice: the bundled frontend, or the page of a server the owner entered. A page can call a native function only where it was granted: in `capabilities/` for the bundled page, at runtime for a server's page. Only the AppImage updates itself: its updates come from a rolling GitHub release and must be signed with the app's key.

## Where to change

- Let the web page call a new native function: `src/desktop/build.rs`, `src/desktop/capabilities/default.json`, `src/desktop/src/main.rs`, `src/desktop/src/mode.rs`
- Change the window, the packages or where updates come from: `src/desktop/tauri.conf.json`
- Move to another Rust or Tauri version: `src/desktop/Cargo.toml`, `src/desktop/mise.toml`

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`capabilities/`](desktop/capabilities.md)                      | Permissions of the Linux desktop app: which native functions its own bundled page may call. |
| [`gen/`](desktop/gen.md)                                        | ? |
| [`src/`](desktop/src.md)                                        | The native program of the Linux desktop app: one window around the web frontend, with app updates and a dev/prod mode. |
| [`.gitignore`](desktop/.gitignore.md)                           | Keeps the desktop app's build output and generated Tauri schemas and permissions out of git. |
| [`Cargo.toml`](desktop/Cargo.toml.md)                           | Rust package manifest of the app for Linux, Windows and Android: Tauri, its plugins and the release profile. |
| [`build-appimage.sh`](desktop/build-appimage.sh.md)             | Builds the AppImage with the GStreamer plugins WebKitGTK needs: build-appimage.sh &lt;tauri CLI command> mise exec --… |
| [`build.rs`](desktop/build.rs.md)                               | Build step of the desktop app: embeds its configuration and puts its own commands under access control. |
| [`mise.toml`](desktop/mise.toml.md)                             | Pins the Rust and Tauri CLI versions the desktop app is built with, installed by `mise install`. |
| [`tauri.android.conf.json`](desktop/tauri.android.conf.json.md) | ? |
| [`tauri.conf.json`](desktop/tauri.conf.json.md)                 | Main configuration of the desktop app: window, bundled frontend, update source and Linux packages. |
| [`tauri.windows.conf.json`](desktop/tauri.windows.conf.json.md) | ? |
