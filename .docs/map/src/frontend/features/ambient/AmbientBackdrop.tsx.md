# `src/frontend/features/ambient/AmbientBackdrop.tsx`

Draws the animated night ocean behind the desktop UI, or in the dark theme a plain grain where it is not animated.

One fixed canvas under everything, visible wherever the shell paints no surface of its own. The scene follows the composer of an empty conversation, and without one on screen moves to the active tab's main area. The sea itself comes from the `deepfocus-ambient` library; this file supplies colors and position, decides when the sea stands still, and recovers from lost graphics contexts.

Consumes:
- The user's animated background setting and the theme's ink and paper colors
- The newest scene anchor on screen, set by an empty conversation's composer, else the active tab's main area
- The baked sea video committed as `public/ambient/night-ocean-900p.webm`; without it the sea is computed live
- The library's per-frame `still` flag: it pauses the video and redraws only when size, place or colors change

Provides:
- The app's backdrop; the ocean's canvas, not the grain's, is shared through `lib/ambientCanvas` with windows that show the same picture, also after a lost graphics context replaces it

Invariants:
- A newly baked video needs a new file name
- Nothing is drawn until the user's settings are known, from this browser's cache or the server; with an outdated cache, a user who turned it off on another device can still see it start
- The color effect runs before the ocean effect, so the first frame has the theme's colors
- The ocean stands still and the grain's timer skips its repaint while the document has no focus; focus inside an embedded frame counts as focus, so `blur` events cannot replace the check
- The grain draws on mount and on every resize even without focus, since resizing the canvas clears it
- Only reduced motion makes the scene jump to a moved anchor; a sea paused for lack of focus still glides there

Facts:
- A preview and an agent's browser never get the animated sea, only the still grain (nothing in the light theme)
- The video is the output of `deepfocus-ambient`'s `npm run render`, scaled to 900 lines with SVT-AV1 preset 2, CRF 50
- The library draws a still sea with its clock at zero: by day clouds and gusts jump when the sea stops and when it goes on, and without the video the waves do too
- While the sea stands still and nothing needs a redraw, the library's animation frame loop keeps running and calls the frame function on every display frame
- The active tab registers a fallback anchor while its content is mounted (not after a render error), so every drawn frame then reads the layout
- A graphics context that stays lost for three seconds is replaced by a fresh canvas; a refused context is retried with growing waits up to a minute
- Reduced motion gets a still picture
- The light theme draws nothing when animation is off

## Directory

- [`src/frontend/features/ambient/`](../ambient.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/ambientCanvas.ts`](../../lib/ambientCanvas.ts.md)
- [`src/frontend/lib/palette.ts`](../../lib/palette.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](../../lib/perf/requestHeaders.ts.md)
- [`src/frontend/packages/chat-ui/src/themeColors.ts`](../../packages/chat-ui/src/themeColors.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AmbientBackdrop`](#interface-AmbientBackdrop) | function | ×1 | ×1 | The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors. | `src/frontend/features/ambient/AmbientBackdrop.tsx:50-58` |

<a id="interface-AmbientBackdrop"></a>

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
