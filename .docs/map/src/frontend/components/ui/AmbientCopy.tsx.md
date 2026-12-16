# `src/frontend/components/ui/AmbientCopy.tsx`

?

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
