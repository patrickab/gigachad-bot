# `src/frontend/features/factory-panel/BrainstormDocument.tsx`

One idea's or plan's document in the Brainstorm panel (contract brainstorm-document): a written page in place of the…

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/features/factory-panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory-panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory-panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormDocument`](#interface-BrainstormDocument) | function | ×1 | ×1 | The document of an idea or plan on tab `tab`; `actions` and `refusal` belong to its card. | `src/frontend/features/factory-panel/BrainstormDocument.tsx:205-268` |

<a id="interface-BrainstormDocument"></a>

**`BrainstormDocument`** · `src/frontend/features/factory-panel/BrainstormDocument.tsx:205-268` · function · ×1 files · ×1 uses

```tsx
export function BrainstormDocument({ document, tab, onSelectTab, refusal, onDismissRefusal, actions }: {
  document: BrainstormDocumentModel
  tab: DocumentTab
  onSelectTab: (tab: DocumentTab) => void
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
})
```

The document of an idea or plan on tab `tab`; `actions` and `refusal` belong to its card.
