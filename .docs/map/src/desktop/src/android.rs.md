# `src/desktop/src/android.rs`

Rust bridge to Android for what only Android can do: restart the app, find and install an update.

Consumes:
- The Kotlin `AppPlugin` in package `dev.gigachadbot.app`

Provides:
- Restart, newer-version check and update install for the app's Rust code

Facts:
- The web view cannot call the plugin itself: it has no permissions for it
- `install_update` returns once Android has the whole APK; installation happens after the app is left or after the user agrees

## Directory

- [`src/desktop/src/`](../src.md)

## Imported by

- [`src/desktop/src/lib.rs`](lib.rs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`init`](#interface-init) | function | ×1 | ×1 |  | `src/desktop/src/android.rs:13-20` |
| [`install_update`](#interface-install_update) | function | ×0 | ×0 | Download the update and hand it to Android, which installs it once the app is left, or asks the user first. | `src/desktop/src/android.rs:44-46` |
| [`newer_version`](#interface-newer_version) | function | ×0 | ×0 | The version `manifest_url` offers when it is newer than the installed one. | `src/desktop/src/android.rs:35-41` |
| [`restart`](#interface-restart) | function | ×0 | ×0 | Start the app anew in a new process. | `src/desktop/src/android.rs:30-32` |

<a id="interface-init"></a>

**`init`** · `src/desktop/src/android.rs:13-20` · function · ×1 files · ×1 uses

```rust
pub fn init() -> TauriPlugin<Wry>
```

<a id="interface-install_update"></a>

**`install_update`** · `src/desktop/src/android.rs:44-46` · function · ×0 files · ×0 uses

```rust
pub fn install_update(app: &AppHandle, manifest_url: &str) -> Result<(), String>
```

Download the update and hand it to Android, which installs it once the app is left, or asks the user first.

<a id="interface-newer_version"></a>

**`newer_version`** · `src/desktop/src/android.rs:35-41` · function · ×0 files · ×0 uses

```rust
pub fn newer_version(app: &AppHandle, manifest_url: &str) -> Result<Option<String>, String>
```

The version `manifest_url` offers when it is newer than the installed one.

<a id="interface-restart"></a>

**`restart`** · `src/desktop/src/android.rs:30-32` · function · ×0 files · ×0 uses

```rust
pub fn restart(app: &AppHandle) -> Result<(), String>
```

Start the app anew in a new process.
