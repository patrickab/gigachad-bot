# `src/frontend/components/ui/snap-view/ModeKeys.tsx`

The keyboard of the modes: Alt and a letter enters or leaves one, arrows walk its list, Escape steps out.

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/center.ts`](../center.ts.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](sidebarTools.ts.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../../app/_components/AppChrome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModeKeys`](#interface-ModeKeys) | function | ×1 | ×1 | `repoInFront` names the checkout of the project in front when no session tells it. | `src/frontend/components/ui/snap-view/ModeKeys.tsx:44-80` |

<a id="interface-ModeKeys"></a>

**`ModeKeys`** · `src/frontend/components/ui/snap-view/ModeKeys.tsx:44-80` · function · ×1 files · ×1 uses

```tsx
export function ModeKeys({ isEnabled, repoInFront }: { isEnabled: boolean; repoInFront: () => string | null })
```

`repoInFront` names the checkout of the project in front when no session tells it.
