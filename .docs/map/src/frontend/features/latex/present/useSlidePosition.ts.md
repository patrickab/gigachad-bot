# `src/frontend/features/latex/present/useSlidePosition.ts`

?

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imported by

- [`src/frontend/features/latex/present/PresentationWindow.tsx`](PresentationWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSlidePosition`](#interface-useSlidePosition) | function | ×1 | ×1 | The shown slide (1-based, clamped to `pageCount`) and `go` to move to one, shared both ways with every window on… | `src/frontend/features/latex/present/useSlidePosition.ts:14-44` |

<a id="interface-useSlidePosition"></a>

**`useSlidePosition`** · `src/frontend/features/latex/present/useSlidePosition.ts:14-44` · function · ×1 files · ×1 uses

```ts
export function useSlidePosition(channelName: string, pageCount: number)
```

The shown slide (1-based, clamped to `pageCount`) and `go` to move to one, shared both ways with every window on `channelName`. A joining window takes the others' slide.
