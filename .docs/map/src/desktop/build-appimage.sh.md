# `src/desktop/build-appimage.sh`

Builds the Linux AppImage of the app with the media plugins its web view needs.
Entry: Script that builds the AppImage: `build-appimage.sh <tauri CLI command>`

Consumes:
- The Tauri CLI command given as arguments
- GStreamer plugins and plugin scanner installed on the build machine
- Optional `TAURI_BUILD_CONFIG`, merged into the Tauri configuration, and `APPIMAGE_CACHE`, a folder that keeps the bundle for the next build

Provides:
- The AppImage under `target/release/bundle/appimage`

Invariants:
- The caller drops `APPIMAGE_CACHE` when the system's packages, `Cargo.lock` or this script changed: a cached build only swaps the program in

Facts:
- Without the GStreamer plugins WebKitGTK's page process aborts at the first media element
- Plugins are listed one by one because copying all includes `libgstpython.so`, which ends that process; a listed plugin that is missing stops the build
- On the cached path the script writes the bundle type mark into the program itself: without it the app never updates itself
- The cached path signs the AppImage only when `TAURI_SIGNING_PRIVATE_KEY` is set

## Directory

- [`src/desktop/`](../desktop.md)
