// Tauri build step: embeds tauri.conf.json, the capabilities and the icons into the binary.
// The app manifest puts the app's own commands under the ACL: a command is callable only where a capability grants it.
fn main() {
    let app_commands = tauri_build::AppManifest::new().commands(&[
        "desktop_update_check",
        "desktop_update_install",
        "desktop_settings_set",
    ]);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(app_commands))
        .expect("failed to run the Tauri build step");
}
