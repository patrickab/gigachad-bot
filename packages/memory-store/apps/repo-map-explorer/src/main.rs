//! The repo-map explorer's desktop app: one window that shows the explorer page of a chosen server. Links to other
//! sites open in the system browser. Address, zoom and window placement survive a restart.

use std::collections::HashSet;
use std::fs;
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::time::Duration;

use tauri::ipc::CapabilityBuilder;
use tauri::menu::{Menu, MenuItem, Submenu};
use tauri::webview::NewWindowResponse;
use tauri::{AppHandle, Manager, Url, Webview, WebviewUrl, WebviewWindowBuilder, Window, WindowEvent};

const MAIN_WINDOW: &str = "main";
const APP_TITLE: &str = "repo-map explorer";
const ADDRESS_FILE_NAME: &str = "server-address";
const ZOOM_FILE_NAME: &str = "page-zoom";
const WINDOW_SIZE_FILE_NAME: &str = "window-size";
const WINDOW_POSITION_FILE_NAME: &str = "window-position";
const CHANGE_ADDRESS_MENU_ID: &str = "change-server-address";
const CHANGE_ADDRESS_PAGE: &str = "tauri://localhost/index.html?change";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_WINDOW_SIZE: (f64, f64) = (1440.0, 900.0);
const MIN_WINDOW_SIZE: (f64, f64) = (640.0, 480.0);
const SHELL_SCRIPT: &str = include_str!("../dist/shell.js");

/// The origins the zoom commands were granted to in this run; a capability cannot be added twice.
#[derive(Default)]
struct GrantedOrigins(Mutex<HashSet<String>>);

/// Accepts only http(s) with a host, a path ending with `/` and neither query nor fragment.
fn parse_server_address(address: &str) -> Result<Url, String> {
    let url = Url::parse(address).map_err(|error| format!("\"{address}\" is no URL: {error}"))?;
    let is_web_url = matches!(url.scheme(), "http" | "https") && url.host_str().is_some();
    let is_plain_address = url.query().is_none() && url.fragment().is_none();
    if !is_web_url || !is_plain_address || !url.path().ends_with('/') {
        return Err(format!("\"{address}\" is no http(s) page address ending with / without query or fragment"));
    }
    Ok(url)
}

fn settings_file(app: &AppHandle, name: &str) -> Result<PathBuf, String> {
    let data_dir = app.path().app_data_dir().map_err(|error| error.to_string())?;
    Ok(data_dir.join(name))
}

/// The trimmed content of a settings file, None when it is missing or unreadable.
fn read_setting(app: &AppHandle, name: &str) -> Option<String> {
    let text = fs::read_to_string(settings_file(app, name).ok()?).ok()?;
    Some(text.trim().to_string())
}

fn write_setting(app: &AppHandle, name: &str, text: &str) -> Result<(), String> {
    let path = settings_file(app, name)?;
    let write = || -> std::io::Result<()> {
        fs::create_dir_all(path.parent().expect("a settings file lies in the data directory"))?;
        fs::write(&path, text)
    };
    write().map_err(|error| format!("cannot write {}: {error}", path.display()))
}

/// Two finite numbers written as "a b", None when the file holds anything else.
fn read_number_pair(app: &AppHandle, name: &str) -> Option<(f64, f64)> {
    let text = read_setting(app, name)?;
    let numbers: Vec<f64> = text.split_whitespace().map(str::parse).collect::<Result<_, _>>().ok()?;
    match numbers[..] {
        [first, second] if first.is_finite() && second.is_finite() => Some((first, second)),
        _ => None,
    }
}

fn stored_server_url(app: &AppHandle) -> Option<Url> {
    parse_server_address(&read_setting(app, ADDRESS_FILE_NAME)?).ok()
}

/// None also when the stored address is not valid.
#[tauri::command]
fn stored_server_address(app: AppHandle) -> Option<String> {
    stored_server_url(&app).map(String::from)
}

#[tauri::command]
fn save_server_address(app: AppHandle, address: String) -> Result<(), String> {
    let server = parse_server_address(&address)?;
    write_setting(&app, ADDRESS_FILE_NAME, &address)?;
    grant_zoom_commands(&app, &server)
}

/// Ok when a TCP connection to the address's host and port opens, else why not.
#[tauri::command]
async fn check_server_reachable(address: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || connect(&address))
        .await
        .map_err(|error| error.to_string())?
}

fn connect(address: &str) -> Result<(), String> {
    let url = parse_server_address(address)?;
    let socket_addresses = url.socket_addrs(|| None).map_err(|error| format!("cannot resolve the host: {error}"))?;
    let mut last_error = String::from("the host resolves to no address");
    for socket_address in socket_addresses {
        match TcpStream::connect_timeout(&socket_address, CONNECT_TIMEOUT) {
            Ok(_) => return Ok(()),
            Err(error) => last_error = format!("{socket_address}: {error}"),
        }
    }
    Err(last_error)
}

/// True for the app's own page and for pages of the stored address's origin.
fn is_trusted_page(app: &AppHandle, url: &Url) -> bool {
    let is_app_page = url.scheme() == "tauri" && url.host_str() == Some("localhost");
    is_app_page || stored_server_url(app).is_some_and(|server| server.origin() == url.origin())
}

fn ensure_trusted_caller(app: &AppHandle, webview: &Webview) -> Result<(), String> {
    // An origin keeps its grant after the address changed, so the grant alone proves nothing
    let url = webview.url().map_err(|error| error.to_string())?;
    if !is_trusted_page(app, &url) {
        return Err(format!("{url} may not call the app: it is neither the app's page nor the stored server's"));
    }
    Ok(())
}

/// Let pages of `server`'s origin call the zoom commands until the app ends.
fn grant_zoom_commands(app: &AppHandle, server: &Url) -> Result<(), String> {
    let origin = server.origin().ascii_serialization();
    let granted_origins = app.state::<GrantedOrigins>();
    let mut granted_origins = granted_origins.0.lock().expect("no thread panics while granting");
    if !granted_origins.insert(origin.clone()) {
        return Ok(());
    }
    let capability = CapabilityBuilder::new(format!("explorer-page-{}", granted_origins.len()))
        .remote(origin)
        .local(false)
        .window(MAIN_WINDOW)
        .permission("allow-stored-page-zoom")
        .permission("allow-set-page-zoom");
    app.add_capability(capability).map_err(|error| error.to_string())
}

/// The stored page zoom as written, not checked for a valid level.
#[tauri::command]
fn stored_page_zoom(app: AppHandle, webview: Webview) -> Result<Option<String>, String> {
    ensure_trusted_caller(&app, &webview)?;
    Ok(read_setting(&app, ZOOM_FILE_NAME))
}

#[tauri::command]
fn set_page_zoom(app: AppHandle, webview: Webview, level: f64) -> Result<(), String> {
    ensure_trusted_caller(&app, &webview)?;
    if !level.is_finite() || level <= 0.0 {
        return Err(format!("the page zoom must be a positive number, got {level}"));
    }
    webview.set_zoom(level).map_err(|error| error.to_string())?;
    write_setting(&app, ZOOM_FILE_NAME, &level.to_string())
}

fn open_in_system_browser(url: &Url) {
    if !matches!(url.scheme(), "http" | "https") {
        eprintln!("not opening {url}: only http(s) links open in the system browser");
        return;
    }
    match Command::new("xdg-open").arg(url.as_str()).spawn() {
        Ok(mut browser_launcher) => {
            std::thread::spawn(move || browser_launcher.wait());
        }
        Err(error) => eprintln!("cannot open {url} in the system browser: {error}"),
    }
}

/// Store the window's size and position in logical pixels, unless it is maximized or minimized.
fn save_window_geometry(window: &Window) -> Result<(), String> {
    let is_normal_state = !window.is_maximized().unwrap_or(false) && !window.is_minimized().unwrap_or(false);
    if !is_normal_state {
        return Ok(());
    }
    let app = window.app_handle();
    let scale_factor = window.scale_factor().map_err(|error| error.to_string())?;
    let size = window.inner_size().map_err(|error| error.to_string())?.to_logical::<f64>(scale_factor);
    write_setting(app, WINDOW_SIZE_FILE_NAME, &format!("{} {}", size.width, size.height))?;
    // Some Wayland compositors do not report a position
    if let Ok(position) = window.outer_position() {
        let position = position.to_logical::<f64>(scale_factor);
        write_setting(app, WINDOW_POSITION_FILE_NAME, &format!("{} {}", position.x, position.y))?;
    }
    Ok(())
}

fn build_main_window(app: &AppHandle) -> tauri::Result<()> {
    let (width, height) = read_number_pair(app, WINDOW_SIZE_FILE_NAME).unwrap_or(DEFAULT_WINDOW_SIZE);
    let navigation_app = app.clone();
    let mut builder = WebviewWindowBuilder::new(app, MAIN_WINDOW, WebviewUrl::App("index.html".into()))
        .title(APP_TITLE)
        .inner_size(width, height)
        .min_inner_size(MIN_WINDOW_SIZE.0, MIN_WINDOW_SIZE.1)
        .initialization_script(SHELL_SCRIPT)
        .on_navigation(move |url| {
            let is_shown_in_window = is_trusted_page(&navigation_app, url);
            if !is_shown_in_window {
                open_in_system_browser(url);
            }
            is_shown_in_window
        })
        .on_new_window(|url, _features| {
            open_in_system_browser(&url);
            NewWindowResponse::Deny
        })
        .on_document_title_changed(|window, title| {
            // WebKit's error page has no title; the app's name beats an empty title bar
            let shown_title = if title.is_empty() { APP_TITLE } else { &title };
            if let Err(error) = window.set_title(shown_title) {
                eprintln!("cannot set the window title: {error}");
            }
        });
    if let Some((x, y)) = read_number_pair(app, WINDOW_POSITION_FILE_NAME) {
        builder = builder.position(x, y);
    }
    builder.build()?;
    Ok(())
}

fn build_menu(app: &AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let change_address =
        MenuItem::with_id(app, CHANGE_ADDRESS_MENU_ID, "Change server address…", true, Some("CmdOrCtrl+Shift+L"))?;
    let server = Submenu::with_items(app, "Server", true, &[&change_address])?;
    Menu::with_items(app, &[&server])
}

fn show_address_page(app: &AppHandle) {
    let window = app.get_webview_window(MAIN_WINDOW).expect("the main window exists while the app runs");
    let page = Url::parse(CHANGE_ADDRESS_PAGE).expect("the address page URL is valid");
    if let Err(error) = window.navigate(page) {
        eprintln!("cannot show the address page: {error}");
    }
}

fn main() {
    // WebKitGTK's window dies with "Error 71 (Protocol error)" on Wayland under the NVIDIA driver's explicit sync
    #[cfg(target_os = "linux")]
    if std::env::var_os("__NV_DISABLE_EXPLICIT_SYNC").is_none() {
        std::env::set_var("__NV_DISABLE_EXPLICIT_SYNC", "1");
    }

    tauri::Builder::default()
        .manage(GrantedOrigins::default())
        .menu(build_menu)
        .on_menu_event(|app, event| {
            if event.id() == CHANGE_ADDRESS_MENU_ID {
                show_address_page(app);
            }
        })
        .on_window_event(|window, event| {
            if !matches!(event, WindowEvent::Moved(_) | WindowEvent::Resized(_)) {
                return;
            }
            if let Err(error) = save_window_geometry(window) {
                eprintln!("cannot save the window geometry: {error}");
            }
        })
        .setup(|app| {
            let app = app.handle();
            if let Some(server) = stored_server_url(app) {
                grant_zoom_commands(app, &server)?;
            }
            build_main_window(app)?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            stored_server_address,
            save_server_address,
            check_server_reachable,
            stored_page_zoom,
            set_page_zoom
        ])
        .run(tauri::generate_context!())
        .expect("failed to run the repo-map explorer app");
}
