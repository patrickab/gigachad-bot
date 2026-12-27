# `src/desktop/Cargo.toml`

Rust package manifest of the app for Linux, Windows and Android: Tauri, its plugins and the release profile.

Provides:
- The dependency set and release profile the app builds use

Invariants:
- `reqwest` and `rustls` keep the version and features the updater plugin uses, so they add nothing to the lock file

Facts:
- The updater, `reqwest` and `rustls` are dependencies of the non-Android targets only
- The HTTP client is built without a TLS crypto provider, so code using it must install one first
- Tauri's default `compression` feature and LTO are off to keep builds short

## Directory

- [`src/desktop/`](../desktop.md)
