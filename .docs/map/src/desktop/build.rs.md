# `src/desktop/build.rs`

Build step of the desktop app: embeds its configuration and puts its own commands under access control.

Listing the app's commands here makes Tauri generate a permission for each, so a page can call one only where a capability grants it.

Consumes:
- `tauri.conf.json`, the capability files and the icons

Provides:
- The generated `allow-desktop-*` permissions that capabilities refer to

Invariants:
- The command list matches the commands registered in `src/main.rs`

Facts:
- A new app command needs four places: this list, the handler in `src/main.rs`, `capabilities/default.json` for the bundled page and the remote permissions in `src/mode.rs` for dev mode

## Directory

- [`src/desktop/`](../desktop.md)
