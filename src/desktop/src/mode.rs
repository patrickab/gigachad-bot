//! The desktop app's two modes and its one stored setting, the server origin (contract desktop-mode).
//!
//! - prod: the main window shows the bundled static export, no menu bar
//! - dev: the main window loads the server origin itself (`dev_mode.rs`)
//! - Settings live in `desktop-settings.json` in the app config dir; whatever cannot be read as a valid
//!   state reads as prod without an origin
//! - Every page load of the main window gets `window.__GIGACHAD_DESKTOP__` before its scripts, so the frontend's
//!   platform module reads mode and origin synchronously
//! - Every settings change restarts the process
//! - Android has prod mode only: no menu bar leads back from a server's page there. Its window opens the phone UI (`/m`,
//!   tauri.android.conf.json)
//! - No address is built in: the only origin is the one the owner enters

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, Url, WebviewUrl, WebviewWindowBuilder};

#[cfg(desktop)]
use crate::dev_mode::open_dev_window;

const SETTINGS_FILE_NAME: &str = "desktop-settings.json";
pub(crate) const MAIN_WINDOW_LABEL: &str = "main";
const ORIGIN_EXAMPLE: &str = "https://host.tailnet.ts.net";
/// Arguments of the Windows webview, other systems ignore them.
///
/// - `force-color-profile`: without it WebView2 converts the page's colors to the monitor's profile, and version 154 tints
///   them yellow on some monitors (MicrosoftEdge/WebView2Feedback#5734). The Linux webview converts nothing
/// - The others are wry's defaults, which setting any argument replaces: compare them when wry is updated
const WEBVIEW2_ARGUMENTS: &str = "--force-color-profile=srgb \
    --disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection --autoplay-policy=no-user-gesture-required";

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
    restart(&app)
}

/// Start the app again, so that it reads the stored settings.
pub fn restart(app: &AppHandle) -> Result<(), String> {
    #[cfg(target_os = "android")]
    return crate::android::restart(app);
    #[cfg(not(target_os = "android"))]
    {
        app.request_restart();
        Ok(())
    }
}

/// Open the main window in the stored mode.
pub fn open_main_window(app: &AppHandle) -> tauri::Result<()> {
    let settings = read_settings(&settings_path(app)?);
    match (settings.mode, settings.server_origin.clone()) {
        #[cfg(desktop)]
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
    if cfg!(mobile) && mode == DesktopMode::Dev {
        return Err("dev mode exists on desktop systems only".into());
    }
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

pub(crate) fn settings_path(app: &AppHandle) -> tauri::Result<PathBuf> {
    Ok(app.path().app_config_dir()?.join(SETTINGS_FILE_NAME))
}

pub(crate) fn read_settings(path: &Path) -> DesktopSettings {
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

pub(crate) fn write_settings(path: &Path, settings: &DesktopSettings) -> Result<(), String> {
    let describe = |error: std::io::Error| format!("could not store {}: {error}", path.display());
    if let Some(directory) = path.parent() {
        fs::create_dir_all(directory).map_err(describe)?;
    }
    let contents = serde_json::to_string_pretty(settings).map_err(|error| error.to_string())?;
    fs::write(path, contents).map_err(describe)
}

/// The main window from tauri.conf.json, with the page global and, if given, another first page.
pub(crate) fn main_window_builder<'a>(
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
    window_config.additional_browser_args = Some(WEBVIEW2_ARGUMENTS.to_string());
    let mut page_global = serde_json::to_value(settings).expect("settings serialize to JSON");
    page_global["os"] = std::env::consts::OS.into();
    let page_global_script = format!("window.__GIGACHAD_DESKTOP__ = Object.freeze({page_global});");
    Ok(WebviewWindowBuilder::from_config(app, &window_config)?
        .initialization_script(page_global_script))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
