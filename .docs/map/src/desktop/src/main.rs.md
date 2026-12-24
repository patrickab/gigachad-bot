# `src/desktop/src/main.rs`

Starts the Linux desktop app: registers native plugins and commands and opens its one window.
Entry: The Linux desktop app

The web frontend owns the app's behaviour and calls the few native functions registered here through its platform module. The native side itself decides which page the window shows, checks the server in dev mode and replaces the app on an update.

Consumes:
- `tauri.conf.json`, embedded at build time

Provides:
- The native commands for updating the app and changing its mode
- Plugins for opening links, notifications and updates

Invariants:
- The opener plugin's own link handler stays off; with the frontend's handler also active an external link would open twice

Facts:
- Explicit sync of the NVIDIA driver is switched off for the process unless the user set the variable: on Wayland the window otherwise dies with "Error 71 (Protocol error)"

## Directory

- [`src/desktop/src/`](../src.md)

## Imports

- [`src/desktop/src/mode.rs`](mode.rs.md)
- [`src/desktop/src/updates.rs`](updates.rs.md)

## Imported by

- [`src/desktop/src/mode.rs`](mode.rs.md)
