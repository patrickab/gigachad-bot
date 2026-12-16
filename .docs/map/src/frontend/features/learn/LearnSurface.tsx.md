# `src/frontend/features/learn/LearnSurface.tsx`

?

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/learn/LearnProvider.tsx`](LearnProvider.tsx.md)
- [`src/frontend/features/learn/items.ts`](items.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/learn/LazyLearn.ts`](LazyLearn.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnSurface`](#interface-LearnSurface) | function | ×0 | ×0 | One learn tab: the slot the shared LearnHarness frame is laid over while the tab is frontmost or previewed in the tab… | `src/frontend/features/learn/LearnSurface.tsx:50-100` |

<a id="interface-LearnSurface"></a>

**`LearnSurface`** · `src/frontend/features/learn/LearnSurface.tsx:50-100` · function · ×0 files · ×0 uses

```tsx
export function LearnSurface({ view, onViewChange }: { view: LearnView; onViewChange: (view: LearnView) => void })
```

One learn tab: the slot the shared LearnHarness frame is laid over while the tab is frontmost or previewed in the tab picker.

- A session the user opens or starts in a tab opened from a project joins that project, unless it already belongs to one
- LearnHarness's own composer and stats bar work inside the frame, the shell drives its model selector and chrome
- A modal dialog in the frame (settings, setup) dims the shell around the frame. A click on the dimmed shell or Escape
  closes it (`close-modal`), Escape never reaches the shell's handlers
- A frame at another protocol version keeps upstream's own UI and the tab asks for a LearnHarness restart
- A deleted session sends the tab showing it to LearnHarness's home, like upstream's sidebar delete
