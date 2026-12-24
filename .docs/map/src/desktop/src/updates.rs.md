# `src/desktop/src/updates.rs`

Lets the desktop app check for a newer release and install it, on request of the frontend.

Consumes:
- The update address and public key in `tauri.conf.json`

Provides:
- A check that reports no update or the available version
- An install that downloads, verifies, replaces the app and restarts it

Invariants:
- A failure reaches the frontend as an error text and does not restart the app, so the running version stays; restoring the file on disk is left to the updater plugin

Facts:
- Only an AppImage updates itself: the `.deb` and the raw binary always report no update
- The install command returns only when there is nothing to install or it failed; on success the app restarts
- The install looks the update up again, so it takes what is current then, not what the check reported

## Directory

- [`src/desktop/src/`](../src.md)

## Imported by

- [`src/desktop/src/main.rs`](main.rs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UpdateCheck`](#interface-UpdateCheck) | type | ×0 | ×0 |  | `src/desktop/src/updates.rs:17-20` |
| [`desktop_update_check`](#interface-desktop_update_check) | function | ×0 | ×0 |  | `src/desktop/src/updates.rs:23-31` |
| [`desktop_update_install`](#interface-desktop_update_install) | function | ×0 | ×0 | Download, verify and install the update, then relaunch; resolves only when no update is available. | `src/desktop/src/updates.rs:35-47` |

<a id="interface-UpdateCheck"></a>

**`UpdateCheck`** · `src/desktop/src/updates.rs:17-20` · type · ×0 files · ×0 uses

```rust
pub enum UpdateCheck
```

<a id="interface-desktop_update_check"></a>

**`desktop_update_check`** · `src/desktop/src/updates.rs:23-31` · function · ×0 files · ×0 uses

```rust
pub async fn desktop_update_check(app: AppHandle) -> Result<UpdateCheck, String>
```

<a id="interface-desktop_update_install"></a>

**`desktop_update_install`** · `src/desktop/src/updates.rs:35-47` · function · ×0 files · ×0 uses

```rust
pub async fn desktop_update_install(app: AppHandle) -> Result<(), String>
```

Download, verify and install the update, then relaunch; resolves only when no update is available.
