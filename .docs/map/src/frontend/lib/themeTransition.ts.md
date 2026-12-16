# `src/frontend/lib/themeTransition.ts`

Color switches share one document, even when several workspace tabs are mounted.

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](../components/content/pdf/PdfZoomControls.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../features/settings/ThemeToggle.tsx.md)
- [`src/frontend/hooks/useFrameThemeName.ts`](../hooks/useFrameThemeName.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`switchColors`](#interface-switchColors) | function | ×2 | ×2 | Apply a color change through the theme bloom: the new palette reveals from the viewport center. | `src/frontend/lib/themeTransition.ts:29-35` |
| [`afterColorReveal`](#interface-afterColorReveal) | function | ×1 | ×1 | Run `callback` once the running color switch shows its reveal, at once without one. Returns the cancel. | `src/frontend/lib/themeTransition.ts:10-21` |

<a id="interface-switchColors"></a>

**`switchColors`** · `src/frontend/lib/themeTransition.ts:29-35` · function · ×2 files · ×2 uses

```ts
export function switchColors(applyColors: () => void)
```

Apply a color change through the theme bloom: the new palette reveals from the viewport center.

- `applyColors` must update the DOM synchronously (wrap React state in `flushSync`)
- A switch during a running bloom waits for it to finish, instead of skipping it to its end state
- Falls back to an instant change without View Transitions or with reduced motion

<a id="interface-afterColorReveal"></a>

**`afterColorReveal`** · `src/frontend/lib/themeTransition.ts:10-21` · function · ×1 files · ×1 uses

```ts
export function afterColorReveal(callback: () => void): () => void
```

Run `callback` once the running color switch shows its reveal, at once without one. Returns the cancel.

- For cross-origin frames: Chrome paints their updates while it holds the page for the switch, so they recolor
  only once the old snapshot (with their old colors) covers them
