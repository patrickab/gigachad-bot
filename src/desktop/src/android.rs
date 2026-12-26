//! The calls into the app's Kotlin side (`gen/android/.../AppPlugin.kt`): restart the app, find and install an update.
//! The webview cannot reach them: the plugin has no permissions, only these functions call it.

use serde::de::DeserializeOwned;
use serde_json::json;
use tauri::plugin::{Builder, PluginHandle, TauriPlugin};
use tauri::{AppHandle, Manager, Wry};

const PLUGIN_PACKAGE: &str = "dev.gigachadbot.app";

struct AppPlugin(PluginHandle<Wry>);

pub fn init() -> TauriPlugin<Wry> {
    Builder::new("android-app")
        .setup(|app, api| {
            app.manage(AppPlugin(api.register_android_plugin(PLUGIN_PACKAGE, "AppPlugin")?));
            Ok(())
        })
        .build()
}

fn call<T: DeserializeOwned>(app: &AppHandle, command: &str, args: serde_json::Value) -> Result<T, String> {
    app.state::<AppPlugin>()
        .0
        .run_mobile_plugin(command, args)
        .map_err(|error| error.to_string())
}

/// Start the app anew in a new process.
pub fn restart(app: &AppHandle) -> Result<(), String> {
    call(app, "restart", json!({}))
}

/// The version `manifest_url` offers when it is newer than the installed one.
pub fn newer_version(app: &AppHandle, manifest_url: &str) -> Result<Option<String>, String> {
    #[derive(serde::Deserialize)]
    struct Answer {
        version: Option<String>,
    }
    call::<Answer>(app, "checkUpdate", json!({ "manifestUrl": manifest_url })).map(|answer| answer.version)
}

/// Download the update and hand it to Android, which installs it once the app is left, or asks the user first.
pub fn install_update(app: &AppHandle, manifest_url: &str) -> Result<(), String> {
    call(app, "installUpdate", json!({ "manifestUrl": manifest_url }))
}
