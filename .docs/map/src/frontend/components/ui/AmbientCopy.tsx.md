# `src/frontend/components/ui/AmbientCopy.tsx`

Shows the app's animated background inside a floating window, lined up with the background around it.

The command picker's floating panel uses it as an opaque backing, so no page content shows through while the window still looks like part of the background. It plays a video stream of the background canvas instead of drawing the picture a second time.

Consumes:
- The app background's canvas, published and announced by the ambient canvas store
- The window's own left and top in viewport px, passed by the owner

Provides:
- A viewport-sized picture shifted so it matches what lies behind the window

Invariants:
- The window it sits in must clip its overflow
- The offset assumes a window without a border: with one, the picture sits off by its width

Facts:
- Renders an empty video, so the window's own colour shows, when there is no background canvas or the browser cannot stream one
- The viewport size is read during render: after a resize it is right only once the owner re-renders

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/ambientCanvas.ts`](../../lib/ambientCanvas.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AmbientCopy`](#interface-AmbientCopy) | function | ×1 | ×1 | The part of the app's background that lies behind a window at `left` and `top`, as that window's own background. Shows… | `src/frontend/components/ui/AmbientCopy.tsx:12-29` |

<a id="interface-AmbientCopy"></a>

**`AmbientCopy`** · `src/frontend/components/ui/AmbientCopy.tsx:12-29` · function · ×1 files · ×1 uses

```tsx
export function AmbientCopy({ left, top }: { left: number; top: number })
```

The part of the app's background that lies behind a window at `left` and `top`, as that window's own background.
Shows nothing while there is no background or the browser cannot copy it.
