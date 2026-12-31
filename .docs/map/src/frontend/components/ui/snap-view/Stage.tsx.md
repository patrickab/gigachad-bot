# `src/frontend/components/ui/snap-view/Stage.tsx`

The middle of a tab: a view opened on its stage slides over the chat, which stays mounted beneath and cannot be reached…

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/CenterCard.tsx`](../CenterCard.tsx.md)
- [`src/frontend/components/ui/center.ts`](../center.ts.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../../app/_components/TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Stage`](#interface-Stage) | function | ×1 | ×2 | `children` with the enclosing tab's stage over them. The box around needs a position. | `src/frontend/components/ui/snap-view/Stage.tsx:32-48` |

<a id="interface-Stage"></a>

**`Stage`** · `src/frontend/components/ui/snap-view/Stage.tsx:32-48` · function · ×1 files · ×2 uses

```tsx
export function Stage({ children }: { children: ReactNode })
```

`children` with the enclosing tab's stage over them. The box around needs a position.
