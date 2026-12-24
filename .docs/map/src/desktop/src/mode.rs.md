# `src/desktop/src/mode.rs`

Decides whether the desktop app shows its bundled frontend or a server's live page, and stores that choice.

In prod mode the window shows the frontend shipped with the app; in dev mode it loads the page of a server the owner entered, after checking that it answers. Dev mode adds a "Desktop" menu, and a failed check shows an error page, both leading back to prod unless the settings file cannot be written, which is only logged.

Consumes:
- `desktop-settings.json` in the app's config directory
- The main window definition in `tauri.conf.json`

Provides:
- The page global `__GIGACHAD_DESKTOP__` with mode and server address, set before any page script runs
- The command that changes mode or server address and restarts the app
- Native permissions for the server's page, limited to exactly the stored address

Invariants:
- Every settings change restarts the process, because Tauri can add a permission grant at runtime but never drop one
- Dev mode needs a stored server address; a change without one is refused and nothing is stored
- The remote permission list equals `capabilities/default.json`

State:
- Mode and server address in `desktop-settings.json`; missing or invalid content reads as prod without an address

Facts:
- The server check waits up to 90 seconds, because the first page compile of a development server is slow
- A server that answers without HTML counts as unavailable: it is a backend address instead of the frontend
- The check installs a TLS crypto provider itself, since the HTTP client is built without one
- The error page's switch link uses a made-up scheme that the navigation handler catches and never loads
- Entered addresses are cut to scheme, host and port

## Directory

- [`src/desktop/src/`](../src.md)

## Imports

- [`src/desktop/src/main.rs`](main.rs.md)

## Imported by

- [`src/desktop/src/main.rs`](main.rs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`open_main_window`](#interface-open_main_window) | function | ×1 | ×1 | Open the main window in the stored mode. | `src/desktop/src/mode.rs:77-85` |
| [`DesktopMode`](#interface-DesktopMode) | type | ×0 | ×0 |  | `src/desktop/src/mode.rs:48-52` |
| [`DesktopSettings`](#interface-DesktopSettings) | class | ×0 | ×0 | The stored settings, also the shape of the page global. | `src/desktop/src/mode.rs:57-60` |
| [`desktop_settings_set`](#interface-desktop_settings_set) | function | ×0 | ×0 | Store the changed settings and restart the app in the resulting mode; a refused change stores nothing. | `src/desktop/src/mode.rs:64-74` |
| [`normalize_server_origin`](#interface-normalize_server_origin) | function | ×0 | ×0 | Normalize an http(s) address to its origin (scheme, host, port); anything else is refused with a message. | `src/desktop/src/mode.rs:88-97` |

<a id="interface-open_main_window"></a>

**`open_main_window`** · `src/desktop/src/mode.rs:77-85` · function · ×1 files · ×1 uses

```rust
pub fn open_main_window(app: &AppHandle) -> tauri::Result<()>
```

Open the main window in the stored mode.

<a id="interface-DesktopMode"></a>

**`DesktopMode`** · `src/desktop/src/mode.rs:48-52` · type · ×0 files · ×0 uses

```rust
pub enum DesktopMode
```

<a id="interface-DesktopSettings"></a>

**`DesktopSettings`** · `src/desktop/src/mode.rs:57-60` · class · ×0 files · ×0 uses

```rust
pub struct DesktopSettings
```

The stored settings, also the shape of the page global.

<a id="interface-desktop_settings_set"></a>

**`desktop_settings_set`** · `src/desktop/src/mode.rs:64-74` · function · ×0 files · ×0 uses

```rust
pub fn desktop_settings_set(
    app: AppHandle,
    mode: Option<DesktopMode>,
    server_origin: Option<String>,
) -> Result<(), String>
```

Store the changed settings and restart the app in the resulting mode; a refused change stores nothing.

<a id="interface-normalize_server_origin"></a>

**`normalize_server_origin`** · `src/desktop/src/mode.rs:88-97` · function · ×0 files · ×0 uses

```rust
pub fn normalize_server_origin(input: &str) -> Result<String, String>
```

Normalize an http(s) address to its origin (scheme, host, port); anything else is refused with a message.
