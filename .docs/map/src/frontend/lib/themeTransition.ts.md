# `src/frontend/lib/themeTransition.ts`

Plays the animated colour change when the theme switches, one switch at a time for the whole page

A theme change reveals the new colours from the centre of the window through the browser's view transitions. Several mounted tabs share one document, so switches are queued here instead of cutting each other off.

Consumes:
- Styles for the transition class and radius variable set on the root element during a switch

Provides:
- A colour change with the reveal, or an instant one without browser support or with reduced motion

Invariants:
- The colour change must update the page synchronously, so React state changes need a forced flush

State:
- The queue of waiting switches, module-level for the whole page

Facts:
- With the reveal the colour change is applied later than the call, after any switch still running; the instant change is applied within the call

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/utils.ts`](utils.ts.md)

## Imported by

- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](../components/content/pdf/PdfZoomControls.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../features/settings/ThemeToggle.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`switchColors`](#interface-switchColors) | function | ×2 | ×2 | Apply a color change with the reveal, after one still running; at once without View Transitions or with reduced motion. | `src/frontend/lib/themeTransition.ts:11-17` |

<a id="interface-switchColors"></a>

**`switchColors`** · `src/frontend/lib/themeTransition.ts:11-17` · function · ×2 files · ×2 uses

```ts
export function switchColors(applyColors: () => void)
```

Apply a color change with the reveal, after one still running; at once without View Transitions or with reduced motion.

`applyColors` must update the DOM synchronously (wrap React state in `flushSync`).
