# `src/desktop/tauri.conf.json`

Main configuration of the desktop app: window, bundled frontend, update source and Linux packages.

Consumes:
- The frontend's static export in `src/frontend/out`, which must be built before the app is bundled
- The `desktop-latest` GitHub release, whose `latest.json` announces updates

Provides:
- The window definition the Rust code builds the main window from
- `.deb` and AppImage packages

Invariants:
- A window labelled `main` must be declared; the app panics at start without it
- Updates must be signed with the key matching `pubkey`

Facts:
- The window is not created automatically (`create: false`): the Rust code opens it, because its first page depends on the stored mode
- Tauri's API is exposed as a page global (`withGlobalTauri`), not only as an import
- No content security policy is set

## Directory

- [`src/desktop/`](../desktop.md)
