# `packages/memory-store/apps/repo-map-explorer/src/main.rs`

The explorer desktop app itself: opens its one window, guards which pages it shows and keeps its settings.
Entry: The repo-map explorer desktop app

The window starts on the app's own address page and then shows the explorer page of the chosen repo-map server. Since that page comes from the network, this program decides which pages stay in the window and which of them may call the app.

Consumes:
- The bundled page and `dist/shell.js`, embedded at build time
- `xdg-open`, for links that leave the explorer

Provides:
- Commands for the server address, the reachability check and the page zoom
- The menu item to change the server, which works on every page, error pages included

Invariants:
- Only the app's page and pages of the stored server's origin are shown; another http(s) link, or one that asks for a new window, opens in the system browser, a link of any other scheme nowhere
- The zoom commands check that the calling page is trusted now, so a server stored earlier loses access after an address change
- A stored address counts only when it is http or https, ends with `/` and has no query or fragment

State:
- Plain text files in the app data directory: `server-address`, `page-zoom`, `window-size`, `window-position`

Facts:
- On Linux the NVIDIA driver's explicit sync is switched off unless the user set the variable: WebKitGTK's window dies with a protocol error under it on Wayland
- A capability cannot be added twice, so the origins already granted are remembered for the run
- The Rust build fails without `dist/shell.js`, so the page must be bundled first
- The reachability check only opens a TCP connection; it does not tell whether a repo-map server answers
- Size and position are not saved while the window is maximised or minimised; a Wayland compositor may ignore the position
- The mouse back/forward buttons need no code: WebKitGTK steps through history as their default action, which the explorer page prevents when it steps itself, so one press is one step
- `page-zoom` is stored and answered unchecked; `page/zoom.ts` decides which levels are valid

## Directory

- [`packages/memory-store/apps/repo-map-explorer/src/`](../src.md)
