# Desktop app (Linux, Tauri 2)

`src/desktop/` wraps the frontend's static export (`src/frontend/out`) in one native window. The app holds no
application logic: it shows the export through Tauri's asset protocol (page origin `tauri://localhost`) and talks to
the server the user chooses at runtime. The frontend's only Tauri-aware code is `src/frontend/lib/platform/`.

## What the app grants

| Piece | Where | Why |
|---|---|---|
| `withGlobalTauri` | `tauri.conf.json` | The platform module uses the injected globals; the frontend has no `@tauri-apps/*` package |
| Opener plugin, `opener:default` | `src/main.rs`, `capabilities/default.json` | `platform.openExternal` and the external-link handler (`plugin:opener\|open_url`, http/https) |
| Opener built with `open_js_links_on_click(false)` | `src/main.rs` | Its own link script plus the platform's handler would open every external link twice |
| Notification plugin, `notification:default` | `src/main.rs`, `capabilities/default.json` | Backs `window.Notification` (used unchanged by `features/pi/notifications.ts`) |
| `csp: null` | `tauri.conf.json` | The webview may fetch, open SSE/WebSockets and load frames from any origin chosen at runtime |
| Updater plugin, `plugins.updater` (`pubkey`, one fixed `endpoints` URL) | `src/main.rs`, `tauri.conf.json` | Self-update from the release `desktop-latest`; the plugin itself grants nothing to the webview (no `updater:*`) |
| App commands `desktop_update_check`, `desktop_update_install` (no arguments), permissions `allow-desktop-update-*` | `src/updates.rs`, `capabilities/default.json` | The frontend's only way to updates; see [Updates](#updates) |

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
(cd src/frontend && npm run build) && (cd src/desktop && mise exec -- cargo tauri build)
```

- The export step downloads the ambient video from GitHub on every run and rewrites `src/frontend/next-env.d.ts`
  (`.next/dev/types` → `.next/types`); do not commit that change
- `cargo tauri build` embeds `src/frontend/out` into the binary: it fails when the export is missing, and a changed export
  needs a rebuild
- Cargo's target directory: `src/desktop/target/` (ignored, as is the generated `src/desktop/gen/`)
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
- Against the dev backend: enter `http://127.0.0.1:8001` as server address
  - The backend trusts the app's origin `tauri://localhost` without configuration (contract `desktop-app`)
- Against the host's server over Tailscale: with Tailscale up on this machine, enter `https://<host>.<tailnet>.ts.net`
  - Tailscale Serve routes `/api` on that origin to the backend
- Zoom: Ctrl+= / Ctrl+- in 10% steps, Ctrl+0 back to the default 125%; the level is kept in the webview's storage (`page-zoom`)
- Changing the server address reloads the app; the choice lives in the webview's `localStorage` in the app's data
  directory (`~/.local/share/dev.gigachad-bot.desktop/`), under the key `SERVER_ORIGIN_STORAGE_KEY` of
  `src/frontend/lib/platform/desktop.ts`

## Updates

Only the AppImage updates itself, from the rolling GitHub release `desktop-latest` of `patrickab/gigachad-bot`.

**In the app**
- `desktop_update_check` → `{ kind: "none" }` or `{ kind: "available", version }`; `none` also when not running from an AppImage (`.deb` and raw binary never update)
- `desktop_update_install` checks again, downloads, verifies the signature against the built-in `pubkey`, replaces the AppImage and relaunches
- Any failure leaves the running version and the AppImage on disk untouched and is logged on stderr (`desktop update <step> failed: <reason>`)
- Trigger (`src/frontend/lib/platform/desktop.ts`): once per page load with a stored server origin, so at launch and after choosing or changing the address
  - Silent: no prompt; on `available` a small "Updating…" pill (element id `desktop-updating`) shows and stays until the relaunch
  - On failure: `console.warn`, the pill goes, the current version keeps running
  - Never later in a session, so a running turn is never interrupted; the browser platform has no update path

**Publishing** (`.github/workflows/desktop.yml`)
- Runs on every push to `master` touching `src/frontend/**` or `src/desktop/**`, and by `workflow_dispatch`; on `ubuntu-22.04` so the AppImage runs on newer glibc
- Only this build produces the `.sig`: it turns on `bundle.createUpdaterArtifacts` through `--config`; the committed config leaves it off, since gate and local builds have no private key and would fail
- Version `0.1.<run_number>`, injected at build time; the committed `tauri.conf.json` version stays the local-build version
- Replaces the assets of release `desktop-latest` (the tag moves to the built commit): the `.AppImage`, its `.sig`, and `latest.json` (uploaded last)
- The app reads `https://github.com/patrickab/gigachad-bot/releases/download/desktop-latest/latest.json`, the only endpoint

**Signing key**
- Private key: passwordless, at `~/.config/gigachad/desktop-updater.key` on the host; never in the repository
- CI reads it from the GitHub secrets `TAURI_SIGNING_PRIVATE_KEY` and `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` (empty) on `patrickab/gigachad-bot`
- Public key: `plugins.updater.pubkey` in `src/desktop/tauri.conf.json`; it must match the secret, or no installed app accepts an update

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
- [ ] The presentation (`/present`) and share (`/share`) pages open
- [ ] First start with no stored address shows the server-address prompt and makes no backend request before an
      address is chosen
- [ ] Changing the address in Settings reloads the app against the new server
- [ ] The theme colours load from the chosen server: `<origin>/api/theme.css` arrives with no flash of the fallback
      colours. In the browser, also check that the console shows no hydration warning about `<head>`

## WebKitGTK: what fails or differs

Observed when launching the build under Xvfb (no GPU):

| Symptom | Cause | Effect |
|---|---|---|
| `MESA-EGL: warning: DRI3 error: Could not get DRI3 device` on stderr | No DRI3 on the X server (Xvfb) | Software rendering; harmless, not seen on a desktop session with a GPU |
| `Notification.permission` reads `default` right at page load, while `plugin:notification\|is_permission_granted` returns `true` | The plugin's shim sets `permission` once its own `is_permission_granted` call resolves | Code reading `permission` during startup sees `default` |
| `GStreamer element autoaudiosink not found`, then the WebKitWebProcess crashes | GStreamer audio plugins missing (Arch: `gst-plugins-good`, `gst-plugin-pipewire`) | The page crashes; install the plugins |
| `/present` and `/share` fail when opened directly with no stored address | `getApiBase()` throws until an address is chosen | Expected: both pages are reached from inside the app |

Not observed yet (hand check): downloads, the GTK file chooser, the external-link handler, notifications on a real
desktop, and plain `http://` servers other than `127.0.0.1` (WebKit may treat them as mixed content).
