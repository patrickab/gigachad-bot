# `packages/memory-store/apps/repo-map-explorer/mise.toml`

Toolchain versions and the build-and-install command of the explorer desktop app.

`mise run install` bundles the page, builds the binary and the AppImage and copies both to `~/.local/bin`; running it again is the update.

Consumes:
- Bun on the PATH, for the page bundle; Rust and the Tauri CLI are installed by mise

Provides:
- The one build path of the app, with pinned Rust and Tauri CLI versions

Invariants:
- The page and shell script are bundled into `dist/` before the Rust build, which embeds them

Facts:
- The old AppImage folder is removed first, because the install step picks the image by a wildcard
- The header comment says to run it in `app/`; the file's folder is `apps/repo-map-explorer/`

## Directory

- [`packages/memory-store/apps/repo-map-explorer/`](../repo-map-explorer.md)
