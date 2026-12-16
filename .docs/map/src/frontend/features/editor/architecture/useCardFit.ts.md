# `src/frontend/features/editor/architecture/useCardFit.ts`

?

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/architectureLabelWidth.ts`](architectureLabelWidth.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCardFit`](#interface-useCardFit) | function | ×1 | ×1 | Auto-fit: the content's natural size is a floor for the card. The card grows when text stops fitting (vertically or… | `src/frontend/features/editor/architecture/useCardFit.ts:12-60` |

<a id="interface-useCardFit"></a>

**`useCardFit`** · `src/frontend/features/editor/architecture/useCardFit.ts:12-60` · function · ×1 files · ×1 uses

```ts
export function useCardFit(data: ArchitectureNodeData, { titleDraft, bulletDrafts, editingTitle, bulletRefs, cardSize }: {
  titleDraft: string
  bulletDrafts: readonly string[]
  editingTitle: boolean
  bulletRefs: RefObject<Array<HTMLTextAreaElement | null>>
  cardSize: { width: number, height: number }
})
```

Auto-fit: the content's natural size is a floor for the card. The card
grows when text stops fitting (vertically or horizontally) and never
shrinks on its own, so a size the user chose sticks until the text needs more.
Also autosizes the bullet textareas. `fitHeight` and `minNodeWidth` are the resize floors;
while `resizingRef` is set the card only measures, so a resize drag is not fought.
