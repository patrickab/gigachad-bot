# `src/frontend/features/ambient`

The desktop UI's animated background: a night ocean behind every view, or if off in the dark theme a plain grain.

The app shell places it under everything, so it shows wherever no panel covers it. The user's animation setting decides whether there is an ocean, which stands still while the window has no focus or the system asks for reduced motion. The theme gives its colors, and the message box of an empty conversation sets where the scene lies, or the active tab's main area when no such box is on screen. The sea itself is drawn by the external `deepfocus-ambient` library from a pre-rendered video committed with the frontend's static files; if the video fails to load or has no picture within five seconds, the library computes the sea live.

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`AmbientBackdrop.tsx`](ambient/AmbientBackdrop.tsx.md) | Draws the animated night ocean behind the desktop UI, or in the dark theme a plain grain where it is not animated. |

## Imports from

- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AmbientBackdrop`](ambient/AmbientBackdrop.tsx.md#interface-AmbientBackdrop) | function | ×1 | ×1 | A fixed layer under the whole app, showing wherever the shell paints no surface of its own. | `src/frontend/features/ambient/AmbientBackdrop.tsx:42-50` |

**`AmbientBackdrop`** · `src/frontend/features/ambient/AmbientBackdrop.tsx:42-50` · function · ×1 files · ×1 uses

```tsx
export function AmbientBackdrop()
```

A fixed layer under the whole app, showing wherever the shell paints no surface of its own.

- The scene follows the newest `anchorScene` on screen and stays where that left it
- Stands still for reduced motion, while the window has no focus and where the browser draws without a graphics card
- Hidden while it has no picture, so the page color shows
