# `src/frontend/features/factory/panel/DecideInbox.tsx`

Inbox in the factory panel of what waits on the owner; a row expands to answer it, approve it or open its plan

Consumes:
- The decision items, ordered and worded by the decide inbox model
- The brainstorm cards' answer field and answer recording, with its per-question draft key

Provides:
- Answering a brainstorm question in place
- A plan approval offers to approve it, when the brainstorm is writable and holds the plan, and to open the plan

Invariants:
- Which row is expanded is held by the caller, so it can open a row from outside

State:
- Each row holds the message of its last refused action

Facts:
- With a read-only brainstorm a question shows a hint instead of the answer field
- Lettered options found in the question's text become the answer field's choices
- An unsent answer is kept per repository and question, so collapsing a row does not lose it

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](planGraph/StateDot.tsx.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecideInbox`](#interface-DecideInbox) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/DecideInbox.tsx:33-43` |

<a id="interface-DecideInbox"></a>

**`DecideInbox`** · `src/frontend/features/factory/panel/DecideInbox.tsx:33-43` · function · ×1 files · ×1 uses

```tsx
export function DecideInbox({ items, expandedId, onToggle, ...controlProps }: DecideInboxProps)
```
