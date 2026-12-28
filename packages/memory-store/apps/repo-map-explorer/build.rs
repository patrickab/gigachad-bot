// Tauri's build step: embeds configuration, capabilities and icons into the binary, and declares the app's commands
// so that a page can call only those a capability grants it.
fn main() {
    const COMMANDS: &[&str] = &[
        "stored_server_address",
        "save_server_address",
        "check_server_reachable",
        "stored_page_zoom",
        "set_page_zoom",
    ];
    let manifest = tauri_build::AppManifest::new().commands(COMMANDS);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(manifest))
        .expect("failed to run the Tauri build step");
}
