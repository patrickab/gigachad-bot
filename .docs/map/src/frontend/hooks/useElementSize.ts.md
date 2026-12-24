# `src/frontend/hooks/useElementSize.ts`

React hook that measures an element's rendered size and follows its resizes without a stale frame

Provides:
- The size is measured before the first paint and rounded to whole pixels, with unchanged sizes causing no render

Facts:
- Resizes commit synchronously inside the observer callback on purpose: a normal render would show layouts derived from the size one frame late
- The first measurement includes padding and border, later ones report the content box only, so they differ on an element that has either
- With a ref object the element is read when the effect runs; an element that mounts later needs a callback ref kept in state

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/chat/ComposerDock.tsx`](../features/chat/ComposerDock.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](../features/latex/present/SlideView.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../features/mobile/files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](../features/mobile/files/PdfFileView.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](../features/pi/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useElementSize`](#interface-useElementSize) | function | ×7 | ×8 | Rounded rendered size of the element mounted in `ref`, measured before paint and tracked with a `ResizeObserver`;… | `src/frontend/hooks/useElementSize.ts:15-33` |

<a id="interface-useElementSize"></a>

**`useElementSize`** · `src/frontend/hooks/useElementSize.ts:15-33` · function · ×7 files · ×8 uses

```ts
export function useElementSize(ref: RefObject<HTMLElement | null> | HTMLElement | null, initial: Size = ZERO_SIZE): Size
```

Rounded rendered size of the element mounted in `ref`, measured before paint and tracked with a `ResizeObserver`; `initial` until the first measurement.
A resize commits synchronously (`flushSync`) inside the observer callback, which runs before paint: layouts derived from the size (the composer dock's lift) never show one frame stale, e.g. while zooming.
`ref` may also be the element itself, from a callback ref kept in state.
