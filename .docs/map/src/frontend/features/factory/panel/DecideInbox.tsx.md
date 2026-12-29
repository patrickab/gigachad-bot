# `src/frontend/features/factory/panel/DecideInbox.tsx`

Inbox in the factory panel of what waits on the owner; a row expands to its answer control or a link to the plan.

Agents ask the owner questions in different ways: an open brainstorm question, a plan awaiting approval, or a structured ask with options and a recommendation. This list gathers them, so the owner answers in one place instead of searching the cards.

Consumes:
- The inbox items, ordered and worded by the decide inbox model
- The backend endpoint that stores an answer to a structured ask and reports its delivery
- The brainstorm cards' answer field and answer recording

Provides:
- Answering of brainstorm questions and structured asks; a plan approval only opens the plan's document, where Approve sits
- The id of an answered structured ask to the caller, which drops it from the open asks
- A `data-decision-id` attribute per row, which the panel uses to scroll to an item
- A control size for the rows' buttons and answer fields, dense by default; the item page asks for press size

Invariants:
- Which row is expanded is held by the caller, so a card's link can open a row
- Choosing an ask's option sends the option's index; an own answer sends text

State:
- Each row holds its last error; an expanded ask holds the draft of the owner's own answer

Facts:
- An ask answer can be stored yet fail to reach the asker: delivery `failed` shows as an error and does not call the answered callback, so the message stays until the next read drops the row; delivery `pending`, which an ask of a plain session gets, counts as answered
- The list itself does not reload brainstorm items after an answer: the action that records it reads the brainstorm again once it settles, and factory notices refresh it too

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
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../../lib/domain/decisions.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecideInbox`](#interface-DecideInbox) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/DecideInbox.tsx:44-54` |

<a id="interface-DecideInbox"></a>

**`DecideInbox`** · `src/frontend/features/factory/panel/DecideInbox.tsx:44-54` · function · ×2 files · ×2 uses

```tsx
export function DecideInbox({ items, expandedId, onToggle, size = "dense", ...controlProps }: DecideInboxProps)
```
