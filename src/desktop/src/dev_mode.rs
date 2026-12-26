//! Dev mode's window: it loads the server origin itself, after a probe of its root (contract desktop-mode; desktop systems only).
//!
//! - A "Desktop" menu leads back to prod, and a failed probe shows an error view with the same switch
//! - Tauri can add a capability at runtime but never drop one: the remote page's grant is added once at startup,
//!   for exactly the stored origin and only in dev mode, and every settings change restarts the process,
//!   which leaves the previous origin with no grant

use std::time::Duration;

use tauri::ipc::CapabilityBuilder;
use tauri::menu::{Menu, MenuItem, Submenu};
use tauri::{AppHandle, Manager, Url, WebviewWindow};

use crate::mode::{
    main_window_builder, read_settings, settings_path, write_settings, DesktopMode, DesktopSettings, MAIN_WINDOW_LABEL,
};

const REMOTE_GRANT_IDENTIFIER: &str = "dev-server-origin";
const REMOTE_PAGE_PERMISSIONS: [&str; 6] = [
    "opener:default",
    "notification:default",
    "core:webview:allow-set-webview-zoom",
    "allow-desktop-update-check",
    "allow-desktop-update-install",
    "allow-desktop-settings-set",
];

/// Long enough for the first compile of a page by `next dev`.
const PROBE_TIMEOUT: Duration = Duration::from_secs(90);

const SWITCH_TO_PROD_MENU_ID: &str = "switch-to-prod";
const SWITCH_TO_PROD_LABEL: &str = "Switch to production mode";
/// The error view's link target: caught by the navigation handler, never loaded.
const SWITCH_TO_PROD_LINK: &str = "gigachad-desktop:switch-to-prod";

pub fn open_dev_window(
    app: &AppHandle,
    settings: &DesktopSettings,
    server_origin: String,
) -> tauri::Result<()> {
    grant_remote_page(app, &server_origin)?;
    let navigation_app = app.clone();
    let window = main_window_builder(app, settings, Some(view_url(&loading_view(&server_origin))))?
        .menu(dev_menu(app)?)
        .on_menu_event(|window, event| {
            if event.id() == SWITCH_TO_PROD_MENU_ID {
                switch_to_prod(window.app_handle());
            }
        })
        .on_navigation(move |url| {
            let is_switch_to_prod = url.as_str() == SWITCH_TO_PROD_LINK;
            if is_switch_to_prod {
                switch_to_prod(&navigation_app);
            }
            !is_switch_to_prod
        })
        .build()?;
    tauri::async_runtime::spawn(show_server_page(window, server_origin));
    Ok(())
}

/// The URL pattern the grant is limited to: exactly the server's origin.
fn remote_grant_pattern(server_origin: &str) -> String {
    server_origin.to_string()
}

fn remote_page_capability(server_origin: &str) -> CapabilityBuilder {
    let capability = CapabilityBuilder::new(REMOTE_GRANT_IDENTIFIER)
        .local(false)
        .remote(remote_grant_pattern(server_origin))
        .window(MAIN_WINDOW_LABEL);
    REMOTE_PAGE_PERMISSIONS
        .iter()
        .fold(capability, |capability, permission| {
            capability.permission(*permission)
        })
}

fn grant_remote_page(app: &AppHandle, server_origin: &str) -> tauri::Result<()> {
    app.add_capability(remote_page_capability(server_origin))
}

fn dev_menu(app: &AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let switch_to_prod = MenuItem::with_id(
        app,
        SWITCH_TO_PROD_MENU_ID,
        SWITCH_TO_PROD_LABEL,
        true,
        None::<&str>,
    )?;
    let desktop = Submenu::with_items(app, "Desktop", true, &[&switch_to_prod])?;
    Menu::with_items(app, &[&desktop])
}

fn switch_to_prod(app: &AppHandle) {
    let stored = settings_path(app)
        .map_err(|error| error.to_string())
        .and_then(|path| {
            let settings = DesktopSettings {
                mode: DesktopMode::Prod,
                ..read_settings(&path)
            };
            write_settings(&path, &settings)
        });
    match stored {
        Ok(()) => app.request_restart(),
        Err(reason) => eprintln!("desktop switch to prod mode failed: {reason}"),
    }
}

async fn show_server_page(window: WebviewWindow, server_origin: String) {
    let page = match probe_server_origin(&server_origin).await {
        Ok(()) => Url::parse(&server_origin).expect("a normalized origin is a URL"),
        Err(reason) => {
            eprintln!("desktop dev server {server_origin} unavailable: {reason}");
            view_url(&error_view(&server_origin, &reason))
        }
    };
    if let Err(error) = window.navigate(page) {
        eprintln!("desktop main window navigation failed: {error}");
    }
}

/// The origin root must answer a success status with an HTML page: an API-only backend fails.
async fn probe_server_origin(server_origin: &str) -> Result<(), String> {
    // reqwest comes without a TLS crypto provider here; the updater installs the same one (ring is the only
    // provider compiled in, its deprecation is about post-quantum key exchange)
    if rustls::crypto::CryptoProvider::get_default().is_none() {
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
    }
    let describe = |error: reqwest::Error| {
        if error.is_timeout() {
            format!("no answer within {} s", PROBE_TIMEOUT.as_secs())
        } else {
            error.to_string()
        }
    };
    let client = reqwest::Client::builder()
        .timeout(PROBE_TIMEOUT)
        .build()
        .map_err(describe)?;
    let response = client.get(server_origin).send().await.map_err(describe)?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("the server answered {status}"));
    }
    let body = response.text().await.map_err(describe)?;
    if !body.to_ascii_lowercase().contains("<html") {
        return Err(
            "the server answered without an HTML page (a backend instead of the frontend?)".into(),
        );
    }
    Ok(())
}

fn loading_view(server_origin: &str) -> String {
    view_page(&format!("<p>Loading {}…</p>", escape_html(server_origin)))
}

fn error_view(server_origin: &str, reason: &str) -> String {
    view_page(&format!(
        "<h1>Could not load {}</h1><p>{}</p><p><a href=\"{SWITCH_TO_PROD_LINK}\">{SWITCH_TO_PROD_LABEL}</a></p>",
        escape_html(server_origin),
        escape_html(reason),
    ))
}

fn view_page(body: &str) -> String {
    format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>GigaChad Bot</title><style>\
         body{{font-family:sans-serif;max-width:40rem;margin:20vh auto;padding:0 1rem;color:#222}}\
         h1{{font-size:1.2rem}}a{{color:#0b57d0}}</style></head><body>{body}</body></html>"
    )
}

fn view_url(html: &str) -> Url {
    let encoded: String = html
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (byte as char).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect();
    Url::parse(&format!("data:text/html;charset=utf-8,{encoded}")).expect("a data URL parses")
}

fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tauri::utils::url::UrlPattern;

    #[test]
    fn the_remote_grant_matches_exactly_the_origin() {
        let pattern: UrlPattern = remote_grant_pattern("https://host.example:9443")
            .parse()
            .unwrap();
        assert!(pattern.test(&Url::parse("https://host.example:9443/m/chat?x=1").unwrap()));
        assert!(!pattern.test(&Url::parse("https://host.example/").unwrap()));
        assert!(!pattern.test(&Url::parse("https://other.example:9443/").unwrap()));
        assert!(!pattern.test(&Url::parse("http://host.example:9443/").unwrap()));
    }
}
