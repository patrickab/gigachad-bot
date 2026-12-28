// The page zoom that a key press, a Ctrl+wheel step or a stored text asks for.

// WebKitGTK renders at the desktop's scale only: a larger default keeps text readable
export const DEFAULT_ZOOM = 1.25;
const ZOOM_STEP = 0.1;
const ZOOM_RANGE = [0.5, 3] as const;

// Physical keys (`code`) too, in case WebKitGTK reports a different `key` (Shift held, numpad)
const ZOOM_IN_CODES = ["Equal", "NumpadAdd"];
const ZOOM_OUT_CODES = ["Minus", "NumpadSubtract"];
const ZOOM_RESET_CODES = ["Digit0", "Numpad0"];

type ZoomKeyEvent = Pick<KeyboardEvent, "ctrlKey" | "metaKey" | "altKey" | "key"> & { code?: string };
type ZoomWheelEvent = Pick<WheelEvent, "ctrlKey" | "deltaY">;

/** `level` moved into the zoom range and rounded to whole percent. */
function clampZoom(level: number): number {
  const clamped = Math.min(ZOOM_RANGE[1], Math.max(ZOOM_RANGE[0], level));
  return Math.round(clamped * 100) / 100;
}

/** The zoom a stored text names, the default when it names none within the range. */
export function zoomFromStored(stored: string | null): number {
  const level = Number(stored);
  const isWithinRange = stored !== null && level >= ZOOM_RANGE[0] && level <= ZOOM_RANGE[1];
  return isWithinRange ? level : DEFAULT_ZOOM;
}

/** The zoom a key press asks for, null when the key is no zoom key. */
export function zoomForKey(event: ZoomKeyEvent, current: number): number | null {
  if (!(event.ctrlKey || event.metaKey) || event.altKey) return null;
  const code = event.code ?? "";
  const isZoomIn = event.key === "=" || event.key === "+" || ZOOM_IN_CODES.includes(code);
  const isZoomOut = event.key === "-" || event.key === "_" || ZOOM_OUT_CODES.includes(code);
  const isReset = event.key === "0" || ZOOM_RESET_CODES.includes(code);
  if (isZoomIn) return clampZoom(current + ZOOM_STEP);
  if (isZoomOut) return clampZoom(current - ZOOM_STEP);
  if (isReset) return DEFAULT_ZOOM;
  return null;
}

/** The zoom a wheel step asks for, null without Ctrl or without vertical movement. */
export function zoomForWheel(event: ZoomWheelEvent, current: number): number | null {
  if (!event.ctrlKey || event.deltaY === 0) return null;
  return clampZoom(current + (event.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP));
}
