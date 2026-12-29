# `src/frontend/components/ui/FindBar.tsx`

The app's own find-in-page bar on Ctrl or Cmd+F, which replaces the browser's.

It highlights hits across the page, steps through those of the area last used and opens collapsed conversation turns on the way.

Consumes:
- The find-in-page library for areas, hits and folded turns
- The CSS Custom Highlight API, styled in the global stylesheet

Provides:
- Search per area with Enter and Shift+Enter stepping, Ctrl or Cmd+arrow to change area and Escape to close

Invariants:
- Mounted once per page
- Its key listeners capture from the page's mount, ahead of notebooks taking Ctrl+F and dialogs taking Enter

Facts:
- Keys owned by their target, such as terminals, are left alone
- A changed page is searched again through a mutation observer, ignoring changes inside the bar
- The turn opened for a hit is collapsed again when the search moves on
- The shown hit is remembered as node and offset because a rewritten text node throws its ranges back to its start

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](IconButton.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/findInPage.ts`](../../lib/findInPage.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/page.tsx`](../../app/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FindBar`](#interface-FindBar) | function | ×1 | ×1 | Mount once per page. Enter and Shift+Enter step through the hits, a press elsewhere or Ctrl/Cmd+arrow changes the area,… | `src/frontend/components/ui/FindBar.tsx:55-411` |

<a id="interface-FindBar"></a>

**`FindBar`** · `src/frontend/components/ui/FindBar.tsx:55-411` · function · ×1 files · ×1 uses

```tsx
export function FindBar()
```

Mount once per page. Enter and Shift+Enter step through the hits, a press elsewhere or Ctrl/Cmd+arrow changes the area,
Escape closes. The hits follow a changing page.
