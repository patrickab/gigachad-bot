// The script the app runs at the start of every page its window shows: applies the stored zoom and changes it with
// Ctrl+= / Ctrl+- / Ctrl+0 and Ctrl+wheel, except over the canvas, which zooms itself. On a page the app does not trust it does nothing.
import { OWN_WHEEL_ATTRIBUTE } from "frontend/wheelGestures";
import { zoomForKey, zoomForWheel, zoomFromStored } from "./zoom.ts";

interface TauriInternals {
  invoke(command: string, args?: Record<string, unknown>): Promise<unknown>;
}

const tauri = (window as Window & { __TAURI_INTERNALS__?: TauriInternals }).__TAURI_INTERNALS__;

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
  // Capture phase, so that the page never sees a zoom key
  window.addEventListener("keydown", (event) => changeZoom(event, zoomForKey(event, zoom)), true);
  const isOverOwnZoom = ({ target }: Event): boolean => target instanceof Element && target.closest(`[${OWN_WHEEL_ATTRIBUTE}]`) !== null;
  window.addEventListener("wheel", (event) => changeZoom(event, isOverOwnZoom(event) ? null : zoomForWheel(event, zoom)), {
    capture: true,
    passive: false,
  });
}

if (tauri !== undefined) {
  installZoom(tauri).catch((error) => console.warn("page zoom unavailable", error));
}
