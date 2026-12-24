# `src/frontend/lib/themeTransition.ts`

Plays the animated colour change when the theme switches, one switch at a time for the whole page

A theme change reveals the new colours from the centre of the window through the browser's view transitions. Several mounted tabs share one document, so switches are queued here instead of cutting each other off.

Consumes:
- Styles for the transition class and radius variable set on the root element during a switch

Provides:
- A colour change with the reveal, or an instant one without browser support or with reduced motion
- A way to run something once the reveal shows, for embedded cross-origin frames

Invariants:
- The colour change must update the page synchronously, so React state changes need a forced flush

State:
- The running transition and the queue of waiting switches, module-level for the whole page

Facts:
- Embedded cross-origin frames recolour only after the old snapshot covers them, because Chrome paints their updates while it holds the page
- With the reveal the colour change is applied later than the call, after any switch still running; the instant change is applied within the call

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](../components/content/pdf/PdfZoomControls.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../features/settings/ThemeToggle.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`switchColors`](#interface-switchColors) | function | ×2 | ×2 | Apply a color change through the theme bloom: the new palette reveals from the viewport center. | `src/frontend/lib/themeTransition.ts:29-35` |
| [`afterColorReveal`](#interface-afterColorReveal) | function | ×0 | ×0 | Run `callback` once the running color switch shows its reveal, at once without one. Returns the cancel. | `src/frontend/lib/themeTransition.ts:10-21` |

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

**`afterColorReveal`** · `src/frontend/lib/themeTransition.ts:10-21` · function · ×0 files · ×0 uses

```ts
export function afterColorReveal(callback: () => void): () => void
```

Run `callback` once the running color switch shows its reveal, at once without one. Returns the cancel.

- For cross-origin frames: Chrome paints their updates while it holds the page for the switch, so they recolor
  only once the old snapshot (with their old colors) covers them
