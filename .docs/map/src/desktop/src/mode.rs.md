# `src/desktop/src/mode.rs`

! The desktop app's two modes and its one stored setting, the server origin (contract desktop-mode). ! ! - prod: the…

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
