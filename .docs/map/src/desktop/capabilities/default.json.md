# `src/desktop/capabilities/default.json`

Grants the app's bundled page the native functions it may call, such as notifications and updates.

In Tauri a page can call a native function only when a capability allows it. This one covers the bundled frontend; a page loaded from a server in dev mode gets its grant at runtime instead.

Consumes:
- Permissions generated for the app's own commands

Provides:
- The native calls open to the bundled page in the `main` window

Invariants:
- The permission list is repeated for the dev-mode page in `src/dev_mode.rs`; a change goes into both

## Directory

- [`src/desktop/capabilities/`](../capabilities.md)
