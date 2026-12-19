# `src/frontend/features/ambient/AmbientBackdrop.tsx`

?

## Directory

- [`src/frontend/features/ambient/`](../ambient.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/ambientCanvas.ts`](../../lib/ambientCanvas.ts.md)
- [`src/frontend/lib/palette.ts`](../../lib/palette.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AmbientBackdrop`](#interface-AmbientBackdrop) | function | ×1 | ×1 | The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors. | `src/frontend/features/ambient/AmbientBackdrop.tsx:40-47` |

<a id="interface-AmbientBackdrop"></a>

**`AmbientBackdrop`** · `src/frontend/features/ambient/AmbientBackdrop.tsx:40-47` · function · ×1 files · ×1 uses

```tsx
export function AmbientBackdrop()
```

The night ocean of `deepfocus-ambient` behind the whole app, in the theme's colors.

- Drawn in `--ink` and `--paper`: by night in the dark theme, by day in the light theme (a white sun in haze over a darker sea)
- One fixed canvas under everything: it shows wherever the shell paints no surface of its own
- The scene follows the newest `anchorScene` on screen (an empty conversation's composer) and stays where that left it
- Reduced motion gets a still sea
- The canvas is hidden while it has no picture (before the first frame, after a lost graphics context), the page color shows. A context that stays lost gets a fresh canvas,
  and a canvas the browser gives no context (WebGL refused after a GPU reset) is retried with a growing wait
