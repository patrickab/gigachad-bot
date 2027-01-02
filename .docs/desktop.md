# The app (Linux, Windows and Android, Tauri 2)

`src/desktop/` wraps the frontend in one native window. The app holds no application logic: in production mode it
shows the bundled static export (`src/frontend/out`), in dev mode a server's live frontend (see [Modes](#modes)), and
talks to the server the user chooses at runtime. One code base serves all systems: "desktop" in names means this app, on
Android too, where it opens the phone UI (`/m`) and has prod mode only. The frontend's only Tauri-aware code is `src/frontend/lib/platform/`.

## What the app grants

| Piece | Where | Why |
|---|---|---|
| `withGlobalTauri` | `tauri.conf.json` | The platform module uses the injected globals; the frontend has no `@tauri-apps/*` package |
| Opener plugin, `opener:default` | `src/main.rs`, `capabilities/default.json` | `platform.openExternal` and the external-link handler (`plugin:opener\|open_url`, http/https) |
| Opener built with `open_js_links_on_click(false)` | `src/main.rs` | Its own link script plus the platform's handler would open every external link twice |
| Notification plugin, `notification:default` | `src/main.rs`, `capabilities/default.json` | Backs `window.Notification` (used unchanged by `lib/platform`) |
| `csp: null` | `tauri.conf.json` | The webview may fetch, open SSE/WebSockets and load frames from any origin chosen at runtime |
| Updater plugin, `plugins.updater` (`pubkey`, one fixed `endpoints` URL) | `src/main.rs`, `tauri.conf.json` | Self-update from the release `desktop-latest`; the plugin itself grants nothing to the webview (no `updater:*`) |
| App commands `desktop_update_check`, `desktop_update_install` (no arguments), permissions `allow-desktop-update-*` | `src/updates.rs`, `capabilities/default.json` | The frontend's only way to updates; see [Updates](#updates) |
| App command `desktop_settings_set` (`{ mode?, serverOrigin? }`), permission `allow-desktop-settings-set` | `src/mode.rs`, `capabilities/default.json` | The frontend's only way to change mode and server address; see [Modes](#modes) |
| Runtime capability `dev-server-origin` for the dev page | `src/dev_mode.rs` | `default.json` covers the bundled page only; see [The dev page's grant](#the-dev-pages-grant) |

- The page's origin is `tauri://localhost` on Linux and `https://tauri.localhost` on Windows and Android (`useHttpsScheme`); the
  backend trusts both (`APP_ORIGINS` in `src/config.py`). A page on `https` cannot call a plain `http://` server except loopback, so the address form refuses one there
- Android's side is Kotlin: `gen/android/` is committed and edited by hand (manifest, signing, `AppPlugin.kt`), only its ignored
  files are generated
- What differs per system lies in `tauri.windows.conf.json` and `tauri.android.conf.json`, merged over `tauri.conf.json`
- Any other IPC command is refused by the ACL (checked: `plugin:fs|read_file` → "not allowed by ACL")
- A new plugin or permission goes into the `desktop-app` contract first
- Downloads use Tauri's default download handling (no dialog/fs plugin)
- Unknown paths fall back like Tauri's asset resolver does: `/x` → `x` → `x.html` → `x/index.html` → `index.html`
  - So `/present` and `/share` load `present.html` and `share.html` without `trailingSlash`

## Prerequisites

- Rust and the Tauri CLI through mise, pinned in `src/desktop/mise.toml` (user level, no system packages):

  ```sh
  cd src/desktop
  mise trust mise.toml   # once per checkout or worktree
  mise install           # rust 1.100.1 (via rustup) and tauri-cli 2.13.1 (prebuilt)
  ```

- WebKitGTK 4.1, GTK 3 and libsoup 3 as system libraries (present on this host)
- The frontend's `node_modules` (`npm ci` in `src/frontend`)

## Build

From the repository root:

```sh
(cd src/frontend && npm run build) && (cd src/desktop && mise exec -- cargo tauri build --bundles deb)
(cd src/desktop && mise exec -- ./build-appimage.sh cargo tauri)   # the AppImage, after the export
```

- Build the AppImage only through `build-appimage.sh` (CI does too): a plain `cargo tauri build` leaves out the GStreamer
  plugins, and the page process aborts at the first media element once a server address is stored
- An AppImage needs at least the glibc it was built with: for another machine, build it on Ubuntu 22.04 as CI does
- `TAURI_BUILD_CONFIG='{"version":"0.1.<n>"}'` stamps the AppImage: the committed `0.1.0` is replaced by the published
  release at the first launch
- Android, with JDK 21, the Android SDK and NDK 28 or newer (`JAVA_HOME`, `ANDROID_HOME`, `NDK_HOME`) and
  `rustup target add aarch64-linux-android`. The signing key comes from the environment (see "Signing key"):

  ```sh
  (cd src/desktop && mise exec -- cargo tauri android build --apk --target aarch64)   # x86_64 for the emulator
  ```

- Windows: only on Windows, `cargo tauri build` makes the NSIS installer (CI does)
- `APP_RELEASE_BUILD=1 npm run build` exports with Turbopack's cache, so a rebuild takes a fraction of the time
- `cargo tauri build` embeds `src/frontend/out` into the binary: it fails when the export is missing, and a changed export
  needs a rebuild
- `cargo test` in `src/desktop` needs `src/frontend/out` to exist (the build step embeds it); the desktop gate builds
  but does not run the tests
- Cargo's target directory: `src/desktop/target/` (ignored, as is the generated `src/desktop/gen/schemas/`)
- Output:
  - Binary: `src/desktop/target/release/gigachad-bot`
  - Bundles: `src/desktop/target/release/bundle/deb/GigaChad Bot_0.1.0_amd64.deb` and
    `.../bundle/appimage/GigaChad Bot_0.1.0_amd64.AppImage`
  - `--bundles deb` skips the AppImage (about 25 s and 125 MB); `--no-bundle` builds only the binary
- Durations on this host (measured):

  | Step | Cold | Warm |
  |---|---|---|
  | Static export | ~3 min 20 s | same, it always rebuilds |
  | `cargo tauri build` | ~4 min (crates compile, AppImage tools download) | ~15 s compile after an export change, ~45 s with both bundles |

- Network: the first build downloads crates (`~/.cargo/registry`) and the AppImage tools (`~/.cache/tauri`); later
  Tauri builds run offline (checked with `unshare -rn` for the binary and the `.deb`). The export step always needs it

## Run

- Binary straight from the build: `src/desktop/target/release/gigachad-bot`
- Or install the `.deb`, or run the AppImage (`chmod +x` first)
- Another Linux machine (checked on Arch with Hyprland): copy the binary, and install the system libraries
  `webkit2gtk-4.1 glib-networking gst-plugins-base gst-plugins-good gst-plugin-pipewire`
  - Without the GStreamer audio plugins (`autoaudiosink not found` on stderr) the WebKitWebProcess crashes
- Against the dev backend: enter `http://127.0.0.1:8001` as server address (prod mode only: it serves no frontend, so
  dev mode's probe refuses it)
  - The backend trusts the app's origin `tauri://localhost` without configuration (contract `desktop-app`)
- Against the host's server over Tailscale: with Tailscale up on this machine, enter `https://<host>.<tailnet>.ts.net`
  - Tailscale Serve routes `/api` on that origin to the backend
- Zoom: Ctrl+= / Ctrl+- or Ctrl+wheel in 10% steps, Ctrl+0 back to the default 125%; Ctrl+wheel and pinches over what zooms itself (canvases, PDFs, plots) leave it alone; the level is kept in the webview's storage (`page-zoom`)

## Modes

| Mode | Main window loads | Menu bar | Page origin |
|---|---|---|---|
| `prod` (default) | The bundled export | None | `tauri://localhost`, on Windows and Android `https://tauri.localhost` |
| `dev` | The entered server origin's root, after a probe | "Desktop › Switch to production mode" | The server origin itself |

- Dev mode is for a server that serves the frontend and `/api` on one origin (a dev instance's `next dev`): frontend
  edits show live through its hot reload, no rebuild of the app
  - The probe: a GET of the origin root must answer a success status with an HTML page, within 90 s (a first
    `next dev` compile is slow); meanwhile a loading view names the origin
  - A failed probe (unreachable, error status, no HTML such as an API-only backend, timeout) shows an error view with
    the origin, the reason and a "Switch to production mode" link; the reason is also logged on stderr
  - Loading and error views are the Tauri side's own pages; the export has none
- Every page load (bundled or remote) gets `window.__GIGACHAD_DESKTOP__ = { mode, serverOrigin, os }` before its scripts

**Where the settings live**
- `desktop-settings.json` in the app config dir (`{"mode", "serverOrigin"}`), written only by the Tauri side; never in
  the page's `localStorage`, whose origin differs between the modes
- A missing or unreadable file, or a stored origin that is not an http(s) address, reads as prod with no address
- Addresses are normalized to scheme, host and port; a path, query or fragment is dropped, other schemes are refused
- Zoom stays in the page's `localStorage`, so each mode (each origin) keeps its own level

**How to switch**
- Settings menu: "Dev mode" switch (disabled while no server address is stored) and the server address row
- Dev mode only: app menu "Desktop › Switch to production mode", which works whatever the page shows
- The error view's "Switch to production mode" link

**Every switch or address change restarts the app**
- The settings are stored, then the process restarts: the window closes and reopens after about a second
- A refused change (bad address, dev without an address) stores nothing and shows its reason in the form
- Under `cargo tauri dev` the relaunched process is detached from the CLI: stopping the CLI no longer stops the app

### The dev page's grant

- `capabilities/default.json` is local only: it grants the bundled page and never a remote one
- At startup in dev mode only, the app adds a capability for exactly the stored origin and the main window, with the
  same permissions as `default.json` (opener, notification, zoom, update and settings commands); prod adds none
- The bare origin covers every path on it; no other host, port or scheme (tested in `src/dev_mode.rs`)
- Tauri cannot remove an added capability: the restart on every change is what leaves a previous origin with no grant
- A permission name that does not resolve panics at startup in dev mode only, so the first dev start is its check

## Updates

The AppImage, the Windows installer's app and the APK update themselves from the rolling GitHub release `desktop-latest` of
`patrickab/gigachad-bot`. The `.deb` and the raw binary never do.

| System | Manifest the app reads | Asset | What happens on an update |
|---|---|---|---|
| Linux | `latest.json` | `gigachad-bot_<version>_amd64.AppImage` | Replaces the AppImage at once; the running app goes on, the next start runs the new version |
| Windows | `latest-windows.json` | `gigachad-bot_<version>_x64-setup.exe` | Waits for a click; then the installer ends the app, runs with a progress bar only and starts the app again; per user, no administrator |
| Android | `latest-android.json` | `gigachad-bot_<version>_arm64.apk` | Downloads at once, installs once the app was left for a minute; see below |

**In the app**
- `desktop_update_check` → `{ kind: "none" }` or `{ kind: "available", version }`; always `none` once the running AppImage replaced itself
- `desktop_update_install` checks again, downloads and installs; on Linux and Windows it verifies the signature against the built-in `pubkey` first
- Any failure leaves the installed version untouched and is logged (`desktop update <step> failed: <reason>`)
- Trigger (`src/frontend/lib/platform/desktop.ts`): once per page load with a stored server origin, so at launch and after choosing or changing the address
  - On `available` a small "Updating…" pill (element id `desktop-updating`) shows while it works; on Windows it first offers "Update and restart"
    - Its "Later" button puts the offer away without installing, until the next page load
  - Never ends the app unasked while it is in use: that would lose a running chat reply and unsent text
  - The browser platform has no update path
- Works in both modes: the dev page holds the update permissions through its runtime grant

**Android** (`gen/android/.../AppPlugin.kt`)
- Installing ends the app, so a downloaded update waits until the app has been away for a minute: a file chooser does not end it
- Unasked only from Android 12 on and once "Install unknown apps" is allowed for the app: until then Android asks at every update
- Android itself accepts only an APK signed with the installed one's key, there is no signature of ours to check

**Publishing** (`.github/workflows/desktop.yml`, `.github/scripts/publish-app.sh`)
- Runs on every push to `master` that touches the frontend, the app or its build, and by `workflow_dispatch`
- `web` exports the frontend once, the three systems build beside it and each publishes when it is ready
- Version `0.1.<run_number>`, injected at build time; the committed `tauri.conf.json` version stays the local-build version
  - Never rename the workflow file: the count restarts, and installed apps see no newer version
- Only this build produces the `.sig`: it turns on `bundle.createUpdaterArtifacts` through `--config`; the committed config leaves it off, since gate and local builds have no private key and would fail
- `latest.json` stays Linux's alone: AppImages installed before the other systems existed read it

**Signing key**
- Private key: passwordless, at `~/.config/gigachad/desktop-updater.key` on the host; never in the repository
- CI reads it from the GitHub secrets `TAURI_SIGNING_PRIVATE_KEY` and `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` (empty) on `patrickab/gigachad-bot`
- Public key: `plugins.updater.pubkey` in `src/desktop/tauri.conf.json`; it must match the secret, or no installed app accepts an update

- Android: `ANDROID_KEYSTORE_BASE64` and `ANDROID_KEYSTORE_PASSWORD`, read by `src/desktop/gen/android/app/build.gradle.kts`
  - Kept in Bitwarden Secrets Manager; `secrets-sync` writes them to `~/.secrets`, which shells load. CI has them as GitHub secrets
  - Never lose the key: with a new one every phone has to uninstall the app first

**Recovery**
- An update breaks the app: download the AppImage from the `desktop-latest` release by hand (or an older build you kept), `chmod +x`, replace the installed one
- The key is lost: generate a new pair (`cargo tauri signer generate`), set both secrets anew, commit the new `pubkey`
  - Installed apps still hold the old key and reject every update signed with the new one: reinstall the AppImage by hand once

## Hand check after a change

The app has no GUI test harness here (no WebKitWebDriver). Run these by hand in the built app:

- [ ] Chat with a Pi session: send, stream, stop
- [ ] File tree and editor: open, edit, save a file
- [ ] Terminal: opens, takes input
- [ ] A Jupyter notebook: opens, runs a cell, shows output
- [ ] The graph views render
- [ ] The PDF viewer shows a PDF
- [ ] A PDF and a Markdown download each save a file (to `~/Downloads`)
- [ ] The GTK file chooser opens from the composer's attach button; cancelling it leaves the composer usable
- [ ] An external link opens in the system browser, exactly once, and the app stays on its page
- [ ] A notification shows (finish a Pi turn while the window is unfocused)
- [ ] Android: a notification shows while the app is open (finish a Pi turn of a session not on screen)
- [ ] The presentation (`/present`) and share (`/share`) pages open
- [ ] First start with no stored address shows the server-address prompt and makes no backend request before an
      address is chosen
- [ ] Changing the address in Settings restarts the app against the new server
- [ ] With a newer release published:
  - Linux: the AppImage is replaced while the app goes on; a page reload shows no second "Updating…", the next start runs the new version
  - Windows: nothing installs until "Update and restart" is clicked; then the new version starts
- [ ] Dev mode, with a dev instance serving frontend and `/api` on one origin:
  - Switching on in Settings restarts into the loading view, then the server's page; the app starts at all (a wrong
    permission name in the runtime grant panics here) and the page has Tauri's IPC globals (zoom keys, an external
    link opening in the system browser)
  - A frontend edit shows in the window without a rebuild
  - An API-only origin (a backend without frontend) or an unreachable one shows the error view; its link returns to prod
  - "Desktop › Switch to production mode" returns to the bundled page
- [ ] The theme colours load from the chosen server: code and link colours come from `<origin>/api/theme.css`, and may
      switch from the fallback once shortly after the start. A server that never answers leaves the window usable, not
      blank. In the browser, also check that the console shows no hydration warning about `<head>`

## WebKitGTK: what fails or differs

Observed when launching the build under Xvfb (no GPU):

| Symptom | Cause | Effect |
|---|---|---|
| `MESA-EGL: warning: DRI3 error: Could not get DRI3 device` on stderr | No DRI3 on the X server (Xvfb) | Software rendering; harmless, not seen on a desktop session with a GPU |
| `Notification.permission` reads `default` right at page load, while `plugin:notification\|is_permission_granted` returns `true` | The plugin's shim sets `permission` once its own `is_permission_granted` call resolves | Code reading `permission` during startup sees `default` |
| `GStreamer element autoaudiosink not found`, then the WebKitWebProcess crashes | GStreamer audio plugins missing: on the host for the binary and the `.deb` (Arch: `gst-plugins-good`, `gst-plugin-pipewire`), in the bundle for an AppImage, which cannot use the host's | The page crashes; install the plugins, or build the AppImage with `build-appimage.sh` |
| `Loading failed, error: FormatError` for the ambient video | WebKitGTK does not play it from `tauri://localhost` | The backdrop falls back to the live-drawn sea |
| `/present` and `/share` fail when opened directly with no stored address | `getApiBase()` throws until an address is chosen | Expected: both pages are reached from inside the app |

Not observed yet (hand check): downloads, the GTK file chooser, the external-link handler, notifications on a real
desktop, and plain `http://` servers other than `127.0.0.1` (WebKit may treat them as mixed content).
