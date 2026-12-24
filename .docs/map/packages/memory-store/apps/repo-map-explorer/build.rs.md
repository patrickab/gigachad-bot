# `packages/memory-store/apps/repo-map-explorer/build.rs`

Build step of the explorer desktop app: embeds its configuration and declares the commands pages may call.

Declaring the commands lets the app's capabilities grant each one separately: some only to the app's own page, the zoom ones also to the chosen server's pages.

Consumes:
- The Tauri configuration, capabilities and icons

Provides:
- A grantable permission per app command

Invariants:
- The command list matches the commands registered in `src/main.rs`; a new command must be added in both, and granted in a capability

## Directory

- [`packages/memory-store/apps/repo-map-explorer/`](../repo-map-explorer.md)
