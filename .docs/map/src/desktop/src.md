# `src/desktop/src`

The native program of the app for Linux, Windows and Android: one window around the web frontend, with app updates.

The program is a thin shell: the web frontend owns the app's behaviour and calls the few native commands registered here. `main.rs` starts the desktop program and Android loads the library directly; both run `lib.rs`, which registers plugins and commands and has `mode.rs` open the window. In prod mode the window shows the frontend shipped with the app; in dev mode, on desktop systems only, `dev_mode.rs` shows the page of a server the owner entered, once that server answered with HTML, else an error page that leads back to prod. The choice is kept in `desktop-settings.json` in the app's config directory, and every change to it restarts the app; `updates.rs` checks for and installs releases, on Android through the Kotlin side that `android.rs` calls.

## Boundaries

- Application logic stays out of here: it belongs in the web frontend, which reaches native functions only through its platform module
- A server's page gets native permissions only for exactly the stored address, and the same ones as `capabilities/default.json` in the parent directory

## Where to change

- Offer the frontend a new native function or plugin: `src/desktop/src/dev_mode.rs`, `src/desktop/src/lib.rs`
- Change what the page knows about the app before its scripts run: `src/desktop/src/mode.rs`
- Fix a window that crashes at start under Wayland with an NVIDIA driver: `src/desktop/src/lib.rs`

## Parent

- [`src/desktop/`](../desktop.md)

## Contents

| Name                                | Description |
| ----------------------------------- | --- |
| [`android.rs`](src/android.rs.md)   | Rust bridge to Android for what only Android can do: restart the app, find and install an update. |
| [`dev_mode.rs`](src/dev_mode.rs.md) | Desktop dev mode: opens the window on a server's live page instead of the bundled one. |
| [`lib.rs`](src/lib.rs.md)           | Start of the app on Linux, Windows and Android: registers plugins and commands and opens its window. |
| [`main.rs`](src/main.rs.md)         | Entry point of the app's desktop program, which only starts the app defined in the crate's library. |
| [`mode.rs`](src/mode.rs.md)         | Stores whether the app shows its bundled frontend or a server's live page, and opens its window accordingly. |
| [`updates.rs`](src/updates.rs.md)   | Lets the app check for a newer release and install it, on request of the frontend. |

## Entry points

- [`src/desktop/src/lib.rs`](src/lib.rs.md) — `run`, the app's entry on desktop and mobile
- [`src/desktop/src/main.rs`](src/main.rs.md) — The desktop program
