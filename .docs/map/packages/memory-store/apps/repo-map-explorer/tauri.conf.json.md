# `packages/memory-store/apps/repo-map-explorer/tauri.conf.json`

Tauri configuration of the explorer desktop app: identity, page bundle, content security and packaging.

Consumes:
- The page bundle in `dist/`
- The icons in `icons/`

Provides:
- An AppImage as the only packaged format
- The content security policy of the app's own page: only its own resources, inline styles allowed

Facts:
- The window list is empty on purpose: `src/main.rs` creates the window with its navigation rules and stored size
- The version is also written in `Cargo.toml`

## Directory

- [`packages/memory-store/apps/repo-map-explorer/`](../repo-map-explorer.md)
