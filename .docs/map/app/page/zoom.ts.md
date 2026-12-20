# `app/page/zoom.ts`

The page zoom the app's keys and Ctrl+wheel ask for (contract explorer-app, "Keys the app owns").

## Directory

- [`app/page/`](../page.md)

## Imported by

- [`app/page/shell.ts`](shell.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`zoomForKey`](#interface-zoomForKey) | function | ×1 | ×1 | The zoom a key press asks for, null when the key is no zoom key. | `app/page/zoom.ts:32-42` |
| [`zoomForWheel`](#interface-zoomForWheel) | function | ×1 | ×1 | The zoom a wheel step asks for, null without Ctrl or without vertical movement. | `app/page/zoom.ts:45-48` |
| [`zoomFromStored`](#interface-zoomFromStored) | function | ×1 | ×1 | The zoom a stored text names, the default when there is none or it is no number within the range. | `app/page/zoom.ts:25-29` |
| [`DEFAULT_ZOOM`](#interface-DEFAULT_ZOOM) | constant | ×0 | ×0 |  | `app/page/zoom.ts:6` |

<a id="interface-zoomForKey"></a>

**`zoomForKey`** · `app/page/zoom.ts:32-42` · function · ×1 files · ×1 uses

```ts
export function zoomForKey(event: ZoomKeyEvent, current: number): number | null
```

The zoom a key press asks for, null when the key is no zoom key.

<a id="interface-zoomForWheel"></a>

**`zoomForWheel`** · `app/page/zoom.ts:45-48` · function · ×1 files · ×1 uses

```ts
export function zoomForWheel(event: ZoomWheelEvent, current: number): number | null
```

The zoom a wheel step asks for, null without Ctrl or without vertical movement.

<a id="interface-zoomFromStored"></a>

**`zoomFromStored`** · `app/page/zoom.ts:25-29` · function · ×1 files · ×1 uses

```ts
export function zoomFromStored(stored: string | null): number
```

The zoom a stored text names, the default when there is none or it is no number within the range.

<a id="interface-DEFAULT_ZOOM"></a>

**`DEFAULT_ZOOM`** · `app/page/zoom.ts:6` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_ZOOM
```
