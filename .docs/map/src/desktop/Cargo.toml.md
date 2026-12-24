# `src/desktop/Cargo.toml`

Rust package manifest of the Linux desktop app: Tauri, its plugins and the crates for probing a server.

The desktop app is a Tauri shell: one native window over the web frontend. Its plugins open links in the system browser, show notifications and update the app.

Provides:
- The dependency set and release profile the desktop build uses

Invariants:
- `reqwest` and `rustls` keep the version and features the updater plugin uses, so they add nothing to the lock file

Facts:
- The HTTP client is built without a TLS crypto provider, so code using it must install one first

## Directory

- [`src/desktop/`](../desktop.md)
