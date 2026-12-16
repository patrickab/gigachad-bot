# `src/frontend/features/editor/architecture/useCardText.ts`

?

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCardText`](#interface-useCardText) | function | ×1 | ×1 | A card's text editor: the title and bullet drafts, moving the caret between them, and one commit of both when focus… | `src/frontend/features/editor/architecture/useCardText.ts:16-146` |

<a id="interface-useCardText"></a>

**`useCardText`** · `src/frontend/features/editor/architecture/useCardText.ts:16-146` · function · ×1 files · ×1 uses

```ts
export function useCardText(data: ArchitectureNodeData, cardRef: RefObject<HTMLDivElement | null>)
```

A card's text editor: the title and bullet drafts, moving the caret between
them, and one commit of both when focus leaves the card. Typing only touches
the drafts, so moving from the heading into the bullets never turns a new
node into an element mid-edit (that swaps its id and would drop the caret).
