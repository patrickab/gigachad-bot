# `src/desktop/mise.toml`

Pins the tool versions the app is built with: Rust, the Tauri CLI and patchelf.

Consumes:
- mise, the per-user tool version manager

Provides:
- A reproducible toolchain for building the app, installed by `mise install`

Facts:
- patchelf is pinned because linuxdeploy sets the GStreamer plugins' library paths with it

## Directory

- [`src/desktop/`](../desktop.md)
