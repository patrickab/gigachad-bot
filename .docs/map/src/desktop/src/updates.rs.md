# `src/desktop/src/updates.rs`

! The two app commands through which the frontend updates the app from the rolling GitHub release. ! ! - The one…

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
