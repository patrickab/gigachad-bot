# `src/frontend/components/ui/FindBar.tsx`

The app's find bar on Ctrl/Cmd+F, in place of the browser's, everywhere but in terminals. It paints the hits of the…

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
