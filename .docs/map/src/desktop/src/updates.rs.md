# `src/desktop/src/updates.rs`

Lets the app check for a newer release and install it, on request of the frontend.

Consumes:
- The update manifest address in the Tauri configuration
- On Linux and Windows Tauri's updater plugin, on Android the app's Android bridge (`android.rs`)

Provides:
- A check that reports no update or the available version
- An install that downloads the update

Invariants:
- A failure is logged on stderr and reaches the frontend as an error text, without a restart

Facts:
- On desktop only an AppImage and the Windows installer's (NSIS) app update themselves; other builds always report no update
- On desktop the install resolves only when there is nothing to install or it failed; on success the app restarts
- On Android the install resolves once Android holds the download, and the app goes on
- The install looks the update up again, so it takes what is current then, not what the check reported

## Directory

- [`src/desktop/src/`](../src.md)

## Imported by

- [`src/desktop/src/lib.rs`](lib.rs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UpdateCheck`](#interface-UpdateCheck) | type | ×0 | ×0 |  | `src/desktop/src/updates.rs:21-24` |
| [`desktop_update_check`](#interface-desktop_update_check) | function | ×0 | ×0 |  | `src/desktop/src/updates.rs:40-45` |
| [`desktop_update_install`](#interface-desktop_update_install) | function | ×0 | ×0 | Download the update; resolves once Android holds it, the app itself goes on. | `src/desktop/src/updates.rs:50-54` |

<a id="interface-UpdateCheck"></a>

**`UpdateCheck`** · `src/desktop/src/updates.rs:21-24` · type · ×0 files · ×0 uses

```rust
pub enum UpdateCheck
```

<a id="interface-desktop_update_check"></a>

**`desktop_update_check`** · `src/desktop/src/updates.rs:40-45` · function · ×0 files · ×0 uses

```rust
pub async fn desktop_update_check(app: AppHandle) -> Result<UpdateCheck, String>
```

<a id="interface-desktop_update_install"></a>

**`desktop_update_install`** · `src/desktop/src/updates.rs:50-54` · function · ×0 files · ×0 uses

```rust
pub async fn desktop_update_install(app: AppHandle) -> Result<(), String>
```

Download the update; resolves once Android holds it, the app itself goes on.
