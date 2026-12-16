# `src/frontend/hooks/useElementSize.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/chat/ComposerDock.tsx`](../features/chat/ComposerDock.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](../features/latex/present/SlideView.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useElementSize`](#interface-useElementSize) | function | ×4 | ×5 | Rounded rendered size of the element mounted in `ref`, measured before paint and tracked with a `ResizeObserver`;… | `src/frontend/hooks/useElementSize.ts:13-31` |

<a id="interface-useElementSize"></a>

**`useElementSize`** · `src/frontend/hooks/useElementSize.ts:13-31` · function · ×4 files · ×5 uses

```ts
export function useElementSize(ref: RefObject<HTMLElement | null> | HTMLElement | null, initial: Size = ZERO_SIZE): Size
```

Rounded rendered size of the element mounted in `ref`, measured before paint and tracked with a `ResizeObserver`; `initial` until the first measurement.
`ref` may also be the element itself, from a callback ref kept in state.
