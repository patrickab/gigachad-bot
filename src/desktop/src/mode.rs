//! The desktop app's two modes and its one stored setting, the server origin (contract desktop-mode).
//!
//! - prod: the main window shows the bundled static export, no menu bar
//! - dev: the main window loads the server origin itself, after a probe of its root; a "Desktop" menu
//!   leads back to prod, and a failed probe shows an error view with the same switch
//! - Settings live in `desktop-settings.json` in the app config dir; whatever cannot be read as a valid
//!   state reads as prod without an origin
//! - Every page load of the main window gets `window.__GIGACHAD_DESKTOP__` before its scripts, so the frontend's
//!   platform module reads mode and origin synchronously
//! - Tauri can add a capability at runtime but never drop one: the remote page's grant is added once at startup,
//!   for exactly the stored origin and only in dev mode, and every settings change restarts the process,
//!   which leaves the previous origin with no grant
//! - No address is built in: the only origin is the one the owner enters

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::ipc::CapabilityBuilder;
use tauri::menu::{Menu, MenuItem, Submenu};
use tauri::{AppHandle, Manager, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

const SETTINGS_FILE_NAME: &str = "desktop-settings.json";
const MAIN_WINDOW_LABEL: &str = "main";
const ORIGIN_EXAMPLE: &str = "https://host.tailnet.ts.net";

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DesktopMode {
    #[default]
    Prod,
    Dev,
}

/// The stored settings, also the shape of the page global.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopSettings {
    pub mode: DesktopMode,
    pub server_origin: Option<String>,
}

/// Store the changed settings and restart the app in the resulting mode; a refused change stores nothing.
#[tauri::command]
pub fn desktop_settings_set(
    app: AppHandle,
    mode: Option<DesktopMode>,
    server_origin: Option<String>,
) -> Result<(), String> {
    let path = settings_path(&app).map_err(|error| error.to_string())?;
    let settings = apply_change(read_settings(&path), mode, server_origin)?;
    write_settings(&path, &settings)?;
    app.request_restart();
    Ok(())
}

/// Open the main window in the stored mode.
pub fn open_main_window(app: &AppHandle) -> tauri::Result<()> {
    let settings = read_settings(&settings_path(app)?);
    match (settings.mode, settings.server_origin.clone()) {
        (DesktopMode::Dev, Some(server_origin)) => open_dev_window(app, &settings, server_origin),
        _ => main_window_builder(app, &settings, None)?
            .build()
            .map(|_| ()),
    }
}

/// Normalize an http(s) address to its origin (scheme, host, port); anything else is refused with a message.
pub fn normalize_server_origin(input: &str) -> Result<String, String> {
    let refusal =
        || format!("expected an http(s) address such as {ORIGIN_EXAMPLE}, got \"{input}\"");
    let url = Url::parse(input.trim()).map_err(|_| refusal())?;
    let is_web_address = matches!(url.scheme(), "http" | "https") && url.host().is_some();
    if !is_web_address {
        return Err(refusal());
    }
    Ok(url.origin().ascii_serialization())
}

fn apply_change(
    current: DesktopSettings,
    mode: Option<DesktopMode>,
    server_origin: Option<String>,
) -> Result<DesktopSettings, String> {
    let server_origin = match server_origin {
        Some(input) => Some(normalize_server_origin(&input)?),
        None => current.server_origin,
    };
    let mode = mode.unwrap_or(current.mode);
    if mode == DesktopMode::Dev && server_origin.is_none() {
        return Err(format!(
            "dev mode needs a server address such as {ORIGIN_EXAMPLE}"
        ));
    }
    Ok(DesktopSettings {
        mode,
        server_origin,
    })
}

fn settings_path(app: &AppHandle) -> tauri::Result<PathBuf> {
    Ok(app.path().app_config_dir()?.join(SETTINGS_FILE_NAME))
}

fn read_settings(path: &Path) -> DesktopSettings {
    fs::read_to_string(path)
        .map(|contents| parse_settings(&contents))
        .unwrap_or_default()
}

fn parse_settings(contents: &str) -> DesktopSettings {
    let Ok(stored) = serde_json::from_str::<DesktopSettings>(contents) else {
        return DesktopSettings::default();
    };
    let Some(stored_origin) = stored.server_origin else {
        return DesktopSettings::default();
    };
    match normalize_server_origin(&stored_origin) {
        Ok(server_origin) => DesktopSettings {
            mode: stored.mode,
            server_origin: Some(server_origin),
        },
        Err(_) => DesktopSettings::default(),
    }
}

fn write_settings(path: &Path, settings: &DesktopSettings) -> Result<(), String> {
    let describe = |error: std::io::Error| format!("could not store {}: {error}", path.display());
    if let Some(directory) = path.parent() {
        fs::create_dir_all(directory).map_err(describe)?;
    }
    let contents = serde_json::to_string_pretty(settings).map_err(|error| error.to_string())?;
    fs::write(path, contents).map_err(describe)
}

/// The main window from tauri.conf.json, with the page global and, if given, another first page.
fn main_window_builder<'a>(
    app: &'a AppHandle,
    settings: &DesktopSettings,
    first_page: Option<Url>,
) -> tauri::Result<WebviewWindowBuilder<'a, tauri::Wry, AppHandle>> {
    let mut window_config = app
        .config()
        .app
        .windows
        .iter()
        .find(|window| window.label == MAIN_WINDOW_LABEL)
        .cloned()
        .expect("tauri.conf.json declares the main window");
    if let Some(url) = first_page {
        window_config.url = WebviewUrl::External(url);
    }
    let page_global = serde_json::to_string(settings).expect("settings serialize to JSON");
    let page_global_script = format!("window.__GIGACHAD_DESKTOP__ = Object.freeze({page_global});");
    Ok(WebviewWindowBuilder::from_config(app, &window_config)?
        .initialization_script(page_global_script))
}

fn open_dev_window(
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

    fn dev_with(server_origin: &str) -> DesktopSettings {
        DesktopSettings {
            mode: DesktopMode::Dev,
            server_origin: Some(server_origin.to_string()),
        }
    }

    #[test]
    fn web_addresses_normalize_to_their_origin() {
        let cases = [
            ("https://host.tailnet.ts.net", "https://host.tailnet.ts.net"),
            (
                "https://Host.example/some/path?query=1#part",
                "https://host.example",
            ),
            ("http://localhost:9000/", "http://localhost:9000"),
            (
                "https://host.example:9443/app?x",
                "https://host.example:9443",
            ),
            ("https://host.example:443", "https://host.example"),
            ("  http://127.0.0.1:9001  ", "http://127.0.0.1:9001"),
        ];
        for (input, expected) in cases {
            assert_eq!(
                normalize_server_origin(input).as_deref(),
                Ok(expected),
                "{input}"
            );
        }
    }

    #[test]
    fn other_schemes_and_non_urls_are_refused() {
        for input in [
            "ftp://host.example",
            "file:///etc/passwd",
            "localhost:9000",
            "host.example",
            "",
            "data:text/html,x",
        ] {
            let refusal = normalize_server_origin(input).expect_err(input);
            assert!(refusal.contains(ORIGIN_EXAMPLE), "{refusal}");
        }
    }

    #[test]
    fn stored_settings_read_as_stored_when_valid() {
        let contents = r#"{"mode": "dev", "serverOrigin": "https://host.example:9443/path"}"#;
        assert_eq!(
            parse_settings(contents),
            dev_with("https://host.example:9443")
        );
        let contents = r#"{"mode": "prod", "serverOrigin": "https://host.example"}"#;
        let expected = DesktopSettings {
            mode: DesktopMode::Prod,
            server_origin: Some("https://host.example".into()),
        };
        assert_eq!(parse_settings(contents), expected);
    }

    #[test]
    fn unusable_settings_read_as_prod_without_origin() {
        let cases = [
            "",
            "not json",
            r#"{"mode": "staging", "serverOrigin": "https://host.example"}"#,
            r#"{"mode": "dev", "serverOrigin": "ftp://host.example"}"#,
            r#"{"mode": "dev", "serverOrigin": null}"#,
            r#"{"mode": "dev"}"#,
        ];
        for contents in cases {
            assert_eq!(
                parse_settings(contents),
                DesktopSettings::default(),
                "{contents}"
            );
        }
    }

    #[test]
    fn a_missing_or_unreadable_file_reads_as_prod_without_origin() {
        let directory =
            std::env::temp_dir().join(format!("gigachad-desktop-mode-test-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        assert_eq!(
            read_settings(&directory.join("absent.json")),
            DesktopSettings::default()
        );
        assert_eq!(read_settings(&directory), DesktopSettings::default());
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn a_change_keeps_absent_fields_and_refuses_dev_without_origin() {
        let current = dev_with("https://host.example");
        let to_prod = apply_change(current.clone(), Some(DesktopMode::Prod), None).unwrap();
        assert_eq!(to_prod.server_origin, current.server_origin);
        assert!(apply_change(DesktopSettings::default(), Some(DesktopMode::Dev), None).is_err());
        assert!(apply_change(current, None, Some("ftp://other".into())).is_err());
    }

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
