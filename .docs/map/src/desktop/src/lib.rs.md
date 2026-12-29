# `src/desktop/src/lib.rs`

Start of the app on Linux, Windows and Android: registers plugins and commands and opens its window.
Entry: `run`, the app's entry on desktop and mobile

Consumes:
- The mode module to open the window in the stored mode
- The update commands and, on Android, the Android plugin

Provides:
- The commands the frontend calls: update check, update install and changing desktop settings

Facts:
- On Linux it disables NVIDIA explicit sync unless the variable is set: under Wayland WebKitGTK's window dies with a protocol error otherwise
- The opener plugin's link script is off because the frontend opens external links itself and they would open twice
- The updater plugin is registered on desktop only

## Directory

- [`src/desktop/src/`](../src.md)

## Imports

- [`src/desktop/src/android.rs`](android.rs.md)
- [`src/desktop/src/dev_mode.rs`](dev_mode.rs.md)
- [`src/desktop/src/mode.rs`](mode.rs.md)
- [`src/desktop/src/updates.rs`](updates.rs.md)

## Imported by

- [`src/desktop/src/dev_mode.rs`](dev_mode.rs.md)
- [`src/desktop/src/mode.rs`](mode.rs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `src/desktop/src/lib.rs:12-40` |

<a id="interface-run"></a>

**`run`** · `src/desktop/src/lib.rs:12-40` · function · ×0 files · ×0 uses

```rust
pub fn run()
```
