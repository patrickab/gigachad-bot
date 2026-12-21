//! Opens the app's one window in the stored mode and registers the plugins and app commands the frontend's
//! platform module calls.
//!
//! - No application logic here: the frontend (`src/frontend/lib/platform/`) owns all behaviour; the self-update
//!   commands live in `updates.rs`, the modes (bundled export or a server's live page) and their settings in
//!   `mode.rs`, which also opens the main window (`create: false` in tauri.conf.json)
//! - The opener's own link script stays off: the platform module installs the one external-link handler,
//!   with both an external link would open twice
//! - Plugins and capabilities follow the desktop-app contract; a new plugin goes into the contract first
//! - NVIDIA on Wayland: WebKitGTK's window dies with "Error 71 (Protocol error)" under the driver's explicit sync,
//!   so it is switched off for this process unless the user set it; other GPUs ignore the variable

mod mode;
mod updates;

fn main() {
    #[cfg(target_os = "linux")]
    if std::env::var_os("__NV_DISABLE_EXPLICIT_SYNC").is_none() {
        std::env::set_var("__NV_DISABLE_EXPLICIT_SYNC", "1");
    }

    let opener = tauri_plugin_opener::Builder::new()
        .open_js_links_on_click(false)
        .build();

    tauri::Builder::default()
        .plugin(opener)
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| Ok(mode::open_main_window(app.handle())?))
        .invoke_handler(tauri::generate_handler![
            updates::desktop_update_check,
            updates::desktop_update_install,
            mode::desktop_settings_set
        ])
        .run(tauri::generate_context!())
        .expect("failed to run the GigaChad Bot desktop app");
}
