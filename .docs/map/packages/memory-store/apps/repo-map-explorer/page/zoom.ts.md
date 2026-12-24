# `packages/memory-store/apps/repo-map-explorer/page/zoom.ts`

Decides which page zoom a key press or Ctrl+wheel step asks for in the explorer desktop app.

Consumes:
- The stored zoom as plain text, and keyboard and wheel events

Provides:
- The next zoom level, or nothing when the event is no zoom gesture
- The fallback to the default when the stored text is missing or out of range

Invariants:
- Zoom stays between 0.5 and 3, in steps of 0.1, rounded to whole percent

Facts:
- The default is 1.25 because WebKitGTK renders at the desktop's scale only, which leaves text too small
- Physical key codes are matched too, in case WebKitGTK reports a different key with Shift or on the numpad
- The logic is a copy of gigachad-bot's desktop zoom; a change there does not arrive here

## Directory

- [`packages/memory-store/apps/repo-map-explorer/page/`](../page.md)

## Imported by

- [`packages/memory-store/apps/repo-map-explorer/page/shell.ts`](shell.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`zoomForKey`](#interface-zoomForKey) | function | ×1 | ×1 | The zoom a key press asks for, null when the key is no zoom key. | `packages/memory-store/apps/repo-map-explorer/page/zoom.ts:32-42` |
| [`zoomForWheel`](#interface-zoomForWheel) | function | ×1 | ×1 | The zoom a wheel step asks for, null without Ctrl or without vertical movement. | `packages/memory-store/apps/repo-map-explorer/page/zoom.ts:45-48` |
| [`zoomFromStored`](#interface-zoomFromStored) | function | ×1 | ×1 | The zoom a stored text names, the default when there is none or it is no number within the range. | `packages/memory-store/apps/repo-map-explorer/page/zoom.ts:25-29` |
| [`DEFAULT_ZOOM`](#interface-DEFAULT_ZOOM) | constant | ×0 | ×0 |  | `packages/memory-store/apps/repo-map-explorer/page/zoom.ts:6` |

<a id="interface-zoomForKey"></a>

**`zoomForKey`** · `packages/memory-store/apps/repo-map-explorer/page/zoom.ts:32-42` · function · ×1 files · ×1 uses

```ts
export function zoomForKey(event: ZoomKeyEvent, current: number): number | null
```

The zoom a key press asks for, null when the key is no zoom key.

<a id="interface-zoomForWheel"></a>

**`zoomForWheel`** · `packages/memory-store/apps/repo-map-explorer/page/zoom.ts:45-48` · function · ×1 files · ×1 uses

```ts
export function zoomForWheel(event: ZoomWheelEvent, current: number): number | null
```

The zoom a wheel step asks for, null without Ctrl or without vertical movement.

<a id="interface-zoomFromStored"></a>

**`zoomFromStored`** · `packages/memory-store/apps/repo-map-explorer/page/zoom.ts:25-29` · function · ×1 files · ×1 uses

```ts
export function zoomFromStored(stored: string | null): number
```

The zoom a stored text names, the default when there is none or it is no number within the range.

<a id="interface-DEFAULT_ZOOM"></a>

**`DEFAULT_ZOOM`** · `packages/memory-store/apps/repo-map-explorer/page/zoom.ts:6` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_ZOOM
```
