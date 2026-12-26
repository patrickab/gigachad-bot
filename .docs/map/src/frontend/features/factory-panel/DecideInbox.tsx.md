# `src/frontend/features/factory-panel/DecideInbox.tsx`

The Factory sidebar's Decide inbox: one collapsed row per item that waits on the owner (model ./decideInbox), expanding…

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory-panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory-panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory-panel/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../lib/domain/decisions.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecideInbox`](#interface-DecideInbox) | function | ×1 | ×1 | The inbox's rows, in the model's order. | `src/frontend/features/factory-panel/DecideInbox.tsx:53-63` |

<a id="interface-DecideInbox"></a>

**`DecideInbox`** · `src/frontend/features/factory-panel/DecideInbox.tsx:53-63` · function · ×1 files · ×1 uses

```tsx
export function DecideInbox({ items, expandedId, onToggle, ...controlProps }: DecideInboxProps)
```

The inbox's rows, in the model's order.
