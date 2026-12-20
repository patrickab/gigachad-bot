//! The two app commands through which the frontend updates the app from the rolling GitHub release.
//!
//! - The one endpoint is `plugins.updater.endpoints` in tauri.conf.json: the `desktop-latest` release's `latest.json`
//! - Only an AppImage updates itself: the `.deb` and the raw binary always see "no update"
//! - The updater plugin verifies the download against `plugins.updater.pubkey` before it replaces the AppImage;
//!   any failure leaves the running version and the AppImage on disk untouched
//! - Every failure is logged on stderr and returned to the frontend as a message string

use serde::Serialize;
use tauri::utils::config::BundleType;
use tauri::utils::platform::bundle_type;
use tauri::AppHandle;
use tauri_plugin_updater::{Update, UpdaterExt};

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum UpdateCheck {
    None,
    Available { version: String },
}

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

async fn find_update(app: &AppHandle) -> Result<Option<Update>, String> {
    if !is_running_from_appimage() {
        return Ok(None);
    }
    let updater = app.updater().map_err(|error| error.to_string())?;
    updater.check().await.map_err(|error| error.to_string())
}

fn is_running_from_appimage() -> bool {
    matches!(bundle_type(), Some(BundleType::AppImage))
}

fn log_failure(step: &str, reason: String) -> String {
    eprintln!("desktop update {step} failed: {reason}");
    reason
}
