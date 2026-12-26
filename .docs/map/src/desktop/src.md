# `src/desktop/src`

The native program of the Linux desktop app: one window around the web frontend, with app updates and a dev/prod mode.

The program is a thin shell: the web frontend owns the app's behaviour and calls the few native commands registered here through its platform module. `main.rs` starts the app, and `mode.rs` opens its window and decides what that window loads. In prod mode this is the frontend shipped with the app; in dev mode it is the page of a server the owner entered, shown only after the server answered with HTML. The choice is kept in `desktop-settings.json` in the app's config directory, and every change to it restarts the app. If the server check fails, an error page leads back to prod; a failed update leaves the running version untouched.

## Boundaries

- Application logic stays out of here: it belongs in the web frontend, which reaches native functions only through its platform module
- A server's page gets native permissions only for exactly the stored address, and the same ones as `capabilities/default.json` in the parent directory

## Where to change

- Offer the frontend a new native function or plugin: `src/desktop/src/main.rs`, `src/desktop/src/mode.rs`
- Change what the page knows about the desktop app before its scripts run: `src/desktop/src/mode.rs`
- Fix a window that crashes at start under Wayland with an NVIDIA driver: `src/desktop/src/main.rs`

## Parent

- [`src/desktop/`](../desktop.md)

## Contents

| Name                                | Description |
| ----------------------------------- | --- |
| [`android.rs`](src/android.rs.md)   | ! The calls into the app's Kotlin side (`gen/android/.../AppPlugin.kt`): restart the app, find and install an update. !… |
| [`dev_mode.rs`](src/dev_mode.rs.md) | ! Dev mode's window: it loads the server origin itself, after a probe of its root (contract desktop-mode; desktop… |
| [`lib.rs`](src/lib.rs.md)           | ! The app on Linux, Windows and Android: opens its one window in the stored mode and registers the plugins and app !… |
| [`main.rs`](src/main.rs.md)         | Starts the Linux desktop app: registers native plugins and commands and opens its one window. |
| [`mode.rs`](src/mode.rs.md)         | Decides whether the desktop app shows its bundled frontend or a server's live page, and stores that choice. |
| [`updates.rs`](src/updates.rs.md)   | Lets the desktop app check for a newer release and install it, on request of the frontend. |

## Entry points

- [`src/desktop/src/main.rs`](src/main.rs.md) — The Linux desktop app
