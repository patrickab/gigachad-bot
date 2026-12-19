//! Opens the app's one window over the static export and registers the plugins the frontend's platform module calls.
//!
//! - No application logic here: the frontend (`src/frontend/lib/platform/`) owns all behaviour
//! - The opener's own link script stays off: the platform module installs the one external-link handler,
//!   with both an external link would open twice
//! - Plugins and capabilities follow the desktop-app contract; a new plugin goes into the contract first
//! - NVIDIA on Wayland: WebKitGTK's window dies with "Error 71 (Protocol error)" under the driver's explicit sync,
//!   so it is switched off for this process unless the user set it; other GPUs ignore the variable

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
        .run(tauri::generate_context!())
        .expect("failed to run the GigaChad Bot desktop app");
}
