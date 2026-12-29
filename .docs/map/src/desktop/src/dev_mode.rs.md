# `src/desktop/src/dev_mode.rs`

Desktop dev mode: opens the window on a server's live page instead of the bundled one.

It grants that server's origin the native calls, shows a loading view while it probes the server, and then loads the page or an error view. A menu entry and a link in the error view lead back to production mode.

Consumes:
- The stored desktop settings and the window builder of the mode module
- A server whose root answers success with an HTML page

Provides:
- The dev-mode window
- Switching back to production, which stores the mode and restarts the app

Invariants:
- The remote page's permission list matches `capabilities/default.json`
- The grant matches exactly the server origin (tested in this file)

Facts:
- Tauri cannot drop a capability again, so it is granted once per process and every settings change restarts the app
- The probe waits 90 s to cover the first compile of `next dev`
- The probe installs rustls's ring provider because reqwest comes without one here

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
