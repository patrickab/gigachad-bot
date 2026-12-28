# `src/desktop/src/dev_mode.rs`

! Dev mode's window (desktop only): loads the server's live page, or an error view when the server fails a probe. ! A…

## Directory

- [`src/desktop/src/`](../src.md)

## Imports

- [`src/desktop/src/lib.rs`](lib.rs.md)
- [`src/desktop/src/mode.rs`](mode.rs.md)

## Imported by

- [`src/desktop/src/lib.rs`](lib.rs.md)
- [`src/desktop/src/mode.rs`](mode.rs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`open_dev_window`](#interface-open_dev_window) | function | ×1 | ×1 |  | `src/desktop/src/dev_mode.rs:32-56` |

<a id="interface-open_dev_window"></a>

**`open_dev_window`** · `src/desktop/src/dev_mode.rs:32-56` · function · ×1 files · ×1 uses

```rust
pub fn open_dev_window(
    app: &AppHandle,
    settings: &DesktopSettings,
    server_origin: String,
) -> tauri::Result<()>
```
