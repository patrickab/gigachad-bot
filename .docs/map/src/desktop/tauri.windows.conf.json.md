# `src/desktop/tauri.windows.conf.json`

Windows settings of the app: a per-user installer and its own update release file.

Consumes:
- `latest-windows.json` of the `desktop-latest` GitHub release

Provides:
- An NSIS installer for the current user only, which downloads the WebView2 bootstrapper
- Updates installed in passive mode

## Directory

- [`src/desktop/`](../desktop.md)
