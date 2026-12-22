// Tauri build step: embeds tauri.conf.json, the capabilities and the icons into the binary, and declares the app's
// commands so the capabilities grant them like plugin commands (capabilities/default.json for the app's own page,
// src/main.rs at runtime for the stored server's origin).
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
