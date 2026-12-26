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

- [`src/desktop/src/dev_mode.rs`](dev_mode.rs.md)
- [`src/desktop/src/lib.rs`](lib.rs.md)

## Imported by

- [`src/desktop/src/dev_mode.rs`](dev_mode.rs.md)
- [`src/desktop/src/lib.rs`](lib.rs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DesktopMode`](#interface-DesktopMode) | type | ×1 | ×1 |  | `src/desktop/src/mode.rs:36-40` |
| [`DesktopSettings`](#interface-DesktopSettings) | class | ×1 | ×2 | The stored settings, also the shape of the page global. | `src/desktop/src/mode.rs:45-48` |
| [`MAIN_WINDOW_LABEL`](#interface-MAIN_WINDOW_LABEL) | constant | ×1 | ×1 |  | `src/desktop/src/mode.rs:24` |
| [`main_window_builder`](#interface-main_window_builder) | function | ×1 | ×1 | The main window from tauri.conf.json, with the page global and, if given, another first page. | `src/desktop/src/mode.rs:158-180` |
| [`open_main_window`](#interface-open_main_window) | function | ×1 | ×1 | Open the main window in the stored mode. | `src/desktop/src/mode.rs:75-84` |
| [`read_settings`](#interface-read_settings) | function | ×1 | ×1 |  | `src/desktop/src/mode.rs:126-130` |
| [`settings_path`](#interface-settings_path) | function | ×1 | ×1 |  | `src/desktop/src/mode.rs:122-124` |
| [`write_settings`](#interface-write_settings) | function | ×1 | ×1 |  | `src/desktop/src/mode.rs:148-155` |
| [`desktop_settings_set`](#interface-desktop_settings_set) | function | ×0 | ×0 | Store the changed settings and restart the app in the resulting mode; a refused change stores nothing. | `src/desktop/src/mode.rs:52-61` |
| [`normalize_server_origin`](#interface-normalize_server_origin) | function | ×0 | ×0 | Normalize an http(s) address to its origin (scheme, host, port); anything else is refused with a message. | `src/desktop/src/mode.rs:87-96` |
| [`restart`](#interface-restart) | function | ×0 | ×0 | Start the app again, so that it reads the stored settings. | `src/desktop/src/mode.rs:64-72` |

<a id="interface-DesktopMode"></a>

**`DesktopMode`** · `src/desktop/src/mode.rs:36-40` · type · ×1 files · ×1 uses

```rust
pub enum DesktopMode
```

<a id="interface-DesktopSettings"></a>

**`DesktopSettings`** · `src/desktop/src/mode.rs:45-48` · class · ×1 files · ×2 uses

```rust
pub struct DesktopSettings
```

The stored settings, also the shape of the page global.

<a id="interface-MAIN_WINDOW_LABEL"></a>

**`MAIN_WINDOW_LABEL`** · `src/desktop/src/mode.rs:24` · constant · ×1 files · ×1 uses

```rust
pub(crate) const MAIN_WINDOW_LABEL: &str
```

<a id="interface-main_window_builder"></a>

**`main_window_builder`** · `src/desktop/src/mode.rs:158-180` · function · ×1 files · ×1 uses

```rust
pub(crate) fn main_window_builder<'a>(
    app: &'a AppHandle,
    settings: &DesktopSettings,
    first_page: Option<Url>,
) -> tauri::Result<WebviewWindowBuilder<'a, tauri::Wry, AppHandle>>
```

The main window from tauri.conf.json, with the page global and, if given, another first page.

<a id="interface-open_main_window"></a>

**`open_main_window`** · `src/desktop/src/mode.rs:75-84` · function · ×1 files · ×1 uses

```rust
pub fn open_main_window(app: &AppHandle) -> tauri::Result<()>
```

Open the main window in the stored mode.

<a id="interface-read_settings"></a>

**`read_settings`** · `src/desktop/src/mode.rs:126-130` · function · ×1 files · ×1 uses

```rust
pub(crate) fn read_settings(path: &Path) -> DesktopSettings
```

<a id="interface-settings_path"></a>

**`settings_path`** · `src/desktop/src/mode.rs:122-124` · function · ×1 files · ×1 uses

```rust
pub(crate) fn settings_path(app: &AppHandle) -> tauri::Result<PathBuf>
```

<a id="interface-write_settings"></a>

**`write_settings`** · `src/desktop/src/mode.rs:148-155` · function · ×1 files · ×1 uses

```rust
pub(crate) fn write_settings(path: &Path, settings: &DesktopSettings) -> Result<(), String>
```

<a id="interface-desktop_settings_set"></a>

**`desktop_settings_set`** · `src/desktop/src/mode.rs:52-61` · function · ×0 files · ×0 uses

```rust
pub fn desktop_settings_set(
    app: AppHandle,
    mode: Option<DesktopMode>,
    server_origin: Option<String>,
) -> Result<(), String>
```

Store the changed settings and restart the app in the resulting mode; a refused change stores nothing.

<a id="interface-normalize_server_origin"></a>

**`normalize_server_origin`** · `src/desktop/src/mode.rs:87-96` · function · ×0 files · ×0 uses

```rust
pub fn normalize_server_origin(input: &str) -> Result<String, String>
```

Normalize an http(s) address to its origin (scheme, host, port); anything else is refused with a message.

<a id="interface-restart"></a>

**`restart`** · `src/desktop/src/mode.rs:64-72` · function · ×0 files · ×0 uses

```rust
pub fn restart(app: &AppHandle) -> Result<(), String>
```

Start the app again, so that it reads the stored settings.
