// Tauri's build step. The app's own commands are listed so that each is callable only where a capability grants it.
fn main() {
    let app_commands = tauri_build::AppManifest::new().commands(&[
        "desktop_update_check",
        "desktop_update_install",
        "desktop_settings_set",
    ]);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(app_commands))
        .expect("failed to run the Tauri build step");
}
