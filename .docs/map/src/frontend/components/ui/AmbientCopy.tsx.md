# `src/frontend/components/ui/AmbientCopy.tsx`

Shows the app's animated background inside a floating window, lined up with the background around it.

The picker's preview window uses it as an opaque backing, so no page content shows through while the window still looks like part of the background. It plays a video stream of the background canvas instead of drawing the picture a second time.

Consumes:
- The app background's canvas, published and announced by the ambient canvas store
- The window's own left and top in viewport px, passed by the owner

Provides:
- A viewport-sized picture shifted so it matches what lies behind the window

Invariants:
- The window it sits in must clip its overflow; the offset subtracts 1px for a window border, so in the picker's preview window, which has none, the picture sits one pixel off

Facts:
- Renders an empty video, so the window's own colour shows, when there is no background canvas or the browser cannot stream one
- The viewport size is read during render: after a resize it is right only once the owner re-renders

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/ambientCanvas.ts`](../../lib/ambientCanvas.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AmbientCopy`](#interface-AmbientCopy) | function | ×1 | ×1 | The app background's picture as a window's own background, lined up with the background around the window. | `src/frontend/components/ui/AmbientCopy.tsx:15-31` |

<a id="interface-AmbientCopy"></a>

**`AmbientCopy`** · `src/frontend/components/ui/AmbientCopy.tsx:15-31` · function · ×1 files · ×1 uses

```tsx
export function AmbientCopy({ left, top }: { left: number; top: number })
```

The app background's picture as a window's own background, lined up with the background around the window.

- A video of the background canvas's stream: frames already drawn, so a video decode, not a second graphics context
- Window-sized and shifted by the window's `left` and `top` (plus its 1px border), so it shows what lies behind the window
- Shows nothing, the window's own color, while the background has no canvas or the browser cannot stream one
