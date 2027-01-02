# `src/desktop/src/updates.rs`

Lets the app check for a newer release and install it, on request of the frontend.

Consumes:
- The update manifest address in the Tauri configuration
- On Linux and Windows Tauri's updater plugin, on Android the app's Android bridge (`android.rs`)

Provides:
- A check that reports no update or the available version
- An install that downloads the update, on desktop also verifies and installs it; it never restarts the app itself

Invariants:
- A failure is logged on stderr and reaches the frontend as an error text

State:
- On desktop a process-wide flag, set after a successful install, makes later checks report no update: the running process is still the old version and would find the update again

Facts:
- On desktop only an AppImage and the Windows installer's (NSIS) app update themselves; other builds always report no update
- On Linux the installed update takes effect at the next start, and the install call returns once it is in place
- On Windows the updater plugin ends the app and the installer starts the new version, so there the call returns only when there is nothing to install or it failed
- On Android the install resolves once Android holds the download, and the app goes on
- The install looks the update up again, so it takes what is current then, not what the check reported

## Directory

- [`src/desktop/src/`](../src.md)

## Imported by

- [`src/desktop/src/lib.rs`](lib.rs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UpdateCheck`](#interface-UpdateCheck) | type | ×0 | ×0 |  | `src/desktop/src/updates.rs:20-23` |
| [`desktop_update_check`](#interface-desktop_update_check) | function | ×0 | ×0 |  | `src/desktop/src/updates.rs:39-44` |
| [`desktop_update_install`](#interface-desktop_update_install) | function | ×0 | ×0 | Download the update; resolves once Android holds it, the app itself goes on. | `src/desktop/src/updates.rs:49-53` |

<a id="interface-UpdateCheck"></a>

**`UpdateCheck`** · `src/desktop/src/updates.rs:20-23` · type · ×0 files · ×0 uses

```rust
pub enum UpdateCheck
```

<a id="interface-desktop_update_check"></a>

**`desktop_update_check`** · `src/desktop/src/updates.rs:39-44` · function · ×0 files · ×0 uses

```rust
pub async fn desktop_update_check(app: AppHandle) -> Result<UpdateCheck, String>
```

<a id="interface-desktop_update_install"></a>

**`desktop_update_install`** · `src/desktop/src/updates.rs:49-53` · function · ×0 files · ×0 uses

```rust
pub async fn desktop_update_install(app: AppHandle) -> Result<(), String>
```

Download the update; resolves once Android holds it, the app itself goes on.
