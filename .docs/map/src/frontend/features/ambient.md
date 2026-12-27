# `src/frontend/features/ambient`

The desktop UI's animated background: a night ocean behind every view, or if off in the dark theme a plain grain.

The app shell places it under everything, so it shows wherever no panel covers it. The user's animation setting decides whether there is an ocean, which stands still while the window has no focus or the system asks for reduced motion. The theme gives its colors, and the message box of an empty conversation sets where the scene lies, or the active tab's main area when no such box is on screen. The sea itself is drawn by the external `deepfocus-ambient` library from a pre-rendered video committed with the frontend's static files; if the video fails to load or has no picture within five seconds, the library computes the sea live.

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`AmbientBackdrop.tsx`](ambient/AmbientBackdrop.tsx.md) | Draws the animated night ocean behind the desktop UI, or in the dark theme a plain grain when animation is turned off. |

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
| [`AmbientBackdrop`](ambient/AmbientBackdrop.tsx.md#interface-AmbientBackdrop) | function | ×1 | ×1 | The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors. | `src/frontend/features/ambient/AmbientBackdrop.tsx:50-58` |

**`AmbientBackdrop`** · `src/frontend/features/ambient/AmbientBackdrop.tsx:50-58` · function · ×1 files · ×1 uses

```tsx
export function AmbientBackdrop()
```

The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors.

- Drawn in `--ink` and `--paper`: by night in the dark theme, by day in the light theme (a white sun in haze over a darker sea)
- One fixed canvas under everything: it shows wherever the shell paints no surface of its own
- The scene follows the newest `anchorScene` on screen (an empty conversation's composer) and stays where that left it
- Reduced motion gets a still sea. A window without focus too, until the focus is back, to spare CPU and GPU
- The canvas is hidden while it has no picture (before the first frame, after a lost graphics context), the page color shows. A context that stays lost gets a fresh canvas,
  and a canvas the browser gives no context (WebGL refused after a GPU reset) is retried with a growing wait
