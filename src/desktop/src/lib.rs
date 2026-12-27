//! The app on Linux, Windows and Android: opens its one window in the stored mode and registers the plugins and app
//! commands the frontend calls.

#[cfg(target_os = "android")]
mod android;
#[cfg(desktop)]
mod dev_mode;
mod mode;
mod updates;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // NVIDIA on Wayland: WebKitGTK's window dies with "Error 71 (Protocol error)" under explicit sync
    #[cfg(target_os = "linux")]
    if std::env::var_os("__NV_DISABLE_EXPLICIT_SYNC").is_none() {
        std::env::set_var("__NV_DISABLE_EXPLICIT_SYNC", "1");
    }

    // The frontend handles external links itself: with the plugin's script too, a link would open twice
    let opener = tauri_plugin_opener::Builder::new()
        .open_js_links_on_click(false)
        .build();

    let builder = tauri::Builder::default()
        .plugin(opener)
        .plugin(tauri_plugin_notification::init());
    #[cfg(desktop)]
    let builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    #[cfg(target_os = "android")]
    let builder = builder.plugin(android::init());
    builder
        .setup(|app| Ok(mode::open_main_window(app.handle())?))
        .invoke_handler(tauri::generate_handler![
            updates::desktop_update_check,
            updates::desktop_update_install,
            mode::desktop_settings_set
        ])
        .run(tauri::generate_context!())
        .expect("failed to run the GigaChad Bot app");
}
