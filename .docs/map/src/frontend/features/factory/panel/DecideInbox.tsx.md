# `src/frontend/features/factory/panel/DecideInbox.tsx`

Inbox in the factory panel of what waits on the owner; a row expands to its answer control or a link to the plan

Consumes:
- The decision items, ordered and worded by the decide inbox model
- The brainstorm cards' answer field and answer recording

Provides:
- Answering a brainstorm question in place; a plan approval only offers to open the plan
- A `data-decision-id` attribute per row, which the overview uses to scroll to an item
- A control size for rows' buttons and answer fields, dense by default

Invariants:
- Which row is expanded is held by the caller, so it can open a row from outside

State:
- Each row holds the message of its last refused action

Facts:
- With a read-only brainstorm a question shows a hint instead of the answer field
- Lettered options found in the question's text become the answer field's choices

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory/panel/AgentLine.tsx`](AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecideInbox`](#interface-DecideInbox) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/DecideInbox.tsx:39-49` |

<a id="interface-DecideInbox"></a>

**`DecideInbox`** · `src/frontend/features/factory/panel/DecideInbox.tsx:39-49` · function · ×2 files · ×2 uses

```tsx
export function DecideInbox({ items, expandedId, onToggle, size = "dense", ...controlProps }: DecideInboxProps)
```
