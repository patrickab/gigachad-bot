// The script the app runs at the start of every page its window shows: the explorer and the app's own page.
// - Installed by src/main.rs as the window's initialization script (bundled to dist/shell.js by mise.toml); runs as
//   a WebKit user script, so the explorer's Content-Security-Policy neither blocks it nor is weakened for it
// - Owns Ctrl+= / Ctrl++ / Ctrl+- / Ctrl+0 and Ctrl+wheel (zoom.ts): capture phase, so the page never sees them
// - Reaches the app through the injected `__TAURI_INTERNALS__`; src/main.rs answers only the app's page and pages of
//   the stored address's origin, so on any other page the calls fail and the zoom keys do nothing
import { zoomForKey, zoomForWheel, zoomFromStored } from "./zoom.ts";

interface TauriInternals {
  invoke(command: string, args?: Record<string, unknown>): Promise<unknown>;
}

const tauri = (window as Window & { __TAURI_INTERNALS__?: TauriInternals }).__TAURI_INTERNALS__;

/** Apply the stored zoom to the window and let the zoom keys and Ctrl+wheel change it. */
async function installZoom(app: TauriInternals): Promise<void> {
  let zoom = zoomFromStored((await app.invoke("stored_page_zoom")) as string | null);
  const setZoom = (level: number): void => {
    zoom = level;
    app.invoke("set_page_zoom", { level }).catch((error) => console.warn("page zoom failed", error));
  };
  setZoom(zoom);
  const changeZoom = (event: Event, level: number | null): void => {
    if (level === null) return;
    event.preventDefault();
    event.stopPropagation();
    setZoom(level);
  };
  window.addEventListener("keydown", (event) => changeZoom(event, zoomForKey(event, zoom)), true);
  window.addEventListener("wheel", (event) => changeZoom(event, zoomForWheel(event, zoom)), {
    capture: true,
    passive: false,
  });
}

if (tauri !== undefined) {
  installZoom(tauri).catch((error) => console.warn("page zoom unavailable", error));
}
