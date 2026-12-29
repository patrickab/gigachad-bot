# `src/desktop/tauri.conf.json`

Main configuration of the app: its window, bundled frontend, update source and Linux packages.

Consumes:
- The frontend's static export in `src/frontend/out`
- The `desktop-latest` GitHub release, whose `latest.json` announces updates

Provides:
- The definition of the window labelled `main`
- .deb and AppImage packages, which the Android and Windows files adjust for their systems

Invariants:
- Updates must be signed with the key matching `pubkey`

Facts:
- The window is not created automatically (`create: false`): the Rust code opens it in the stored mode
- Tauri's API is exposed as a page global (`withGlobalTauri`)
- No content security policy is set

## Directory

- [`src/desktop/`](../desktop.md)
