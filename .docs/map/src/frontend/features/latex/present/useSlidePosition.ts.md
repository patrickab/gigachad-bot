# `src/frontend/features/latex/present/useSlidePosition.ts`

Keeps every window of a presentation on the same slide.

Consumes:
- A BroadcastChannel named per presentation, which connects windows of the same origin

Provides:
- Moving in any window moves all of them; a window that joins takes over the others' slide

Invariants:
- The shown slide is 1-based and clamped to the page count

State:
- The requested slide in component state; nothing is persisted

Facts:
- A received slide is kept unclamped until the PDF's page count is known, so a joining window does not lose it
- Moving before the page count is known goes to slide 1 and broadcasts that to the other windows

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
