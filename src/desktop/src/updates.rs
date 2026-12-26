//! The two app commands through which the frontend updates the app from the rolling GitHub release.
//!
//! - The one endpoint is `plugins.updater.endpoints`, a manifest per system: tauri.conf.json names Linux's, the
//!   `tauri.<system>.conf.json` files the others'
//! - Only an AppImage, the Windows installer's app and the APK update themselves: the `.deb` and the raw binary always see "no update"
//! - Linux and Windows: the updater plugin verifies the download against `plugins.updater.pubkey` before it replaces the app;
//!   any failure leaves the running version untouched
//! - Android: the plugin does not exist there. `AppPlugin.kt` downloads the APK, and Android itself refuses one signed with
//!   another key
//! - Every failure is logged on stderr and returned to the frontend as a message string

use serde::Serialize;
use tauri::AppHandle;
#[cfg(desktop)]
use tauri::utils::{config::BundleType, platform::bundle_type};
#[cfg(desktop)]
use tauri_plugin_updater::{Update, UpdaterExt};

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum UpdateCheck {
    None,
    Available { version: String },
}

#[cfg(target_os = "android")]
fn manifest_url(app: &AppHandle) -> Result<String, String> {
    app.config()
        .plugins
        .0
        .get("updater")
        .and_then(|updater| updater["endpoints"][0].as_str())
        .map(str::to_string)
        .ok_or_else(|| "tauri.android.conf.json names no update manifest".to_string())
}

// Async, so the download never blocks the main thread
#[cfg(target_os = "android")]
#[tauri::command]
pub async fn desktop_update_check(app: AppHandle) -> Result<UpdateCheck, String> {
    let version = manifest_url(&app)
        .and_then(|url| crate::android::newer_version(&app, &url))
        .map_err(|reason| log_failure("check", reason))?;
    Ok(version.map_or(UpdateCheck::None, |version| UpdateCheck::Available { version }))
}

/// Download the update; resolves once Android holds it, the app itself goes on.
#[cfg(target_os = "android")]
#[tauri::command]
pub async fn desktop_update_install(app: AppHandle) -> Result<(), String> {
    manifest_url(&app)
        .and_then(|url| crate::android::install_update(&app, &url))
        .map_err(|reason| log_failure("install", reason))
}

#[cfg(desktop)]
#[tauri::command]
pub async fn desktop_update_check(app: AppHandle) -> Result<UpdateCheck, String> {
    let update = find_update(&app)
        .await
        .map_err(|reason| log_failure("check", reason))?;
    Ok(match update {
        None => UpdateCheck::None,
        Some(update) => UpdateCheck::Available { version: update.version },
    })
}

/// Download, verify and install the update, then relaunch; resolves only when no update is available.
#[cfg(desktop)]
#[tauri::command]
pub async fn desktop_update_install(app: AppHandle) -> Result<(), String> {
    let update = find_update(&app)
        .await
        .map_err(|reason| log_failure("install", reason))?;
    let Some(update) = update else {
        return Ok(());
    };
    update
        .download_and_install(|_, _| {}, || {})
        .await
        .map_err(|error| log_failure("install", error.to_string()))?;
    app.restart()
}

#[cfg(desktop)]
async fn find_update(app: &AppHandle) -> Result<Option<Update>, String> {
    if !updates_itself() {
        return Ok(None);
    }
    let updater = app.updater().map_err(|error| error.to_string())?;
    updater.check().await.map_err(|error| error.to_string())
}

#[cfg(desktop)]
fn updates_itself() -> bool {
    matches!(bundle_type(), Some(BundleType::AppImage | BundleType::Nsis))
}

fn log_failure(step: &str, reason: String) -> String {
    eprintln!("desktop update {step} failed: {reason}");
    reason
}
