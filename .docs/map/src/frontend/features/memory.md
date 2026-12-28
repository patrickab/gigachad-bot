# `src/frontend/features/memory`

The Memory window: where the user reads and corrects what the assistant remembers about them, sorted by topic.

The assistant's long-term memory of the user is a tree of topics, each with a one-line description and a list of facts, kept on the host and reached through the backend. This tool of the left sidebar lets the user check it and edit, add or delete entries by hand. The same adapter can turn another memory-store plugin, whose content reads as topics with facts, into such a tool.

The app's shell registers the view that `snapMemoryView.tsx` defines, which loads the display code on demand. `MemoryLibrary.tsx` draws the overview of topics and, beside the current tab, one topic as a page; both hand their edits to `useMemoryLibrary.ts`. That hook shows an edit at once, writes edits one after another, and then has every open view read again, as it also does every few seconds while shown because agents write too. A failed write, such as a conflict with a change made elsewhere, appears as an error text; a deletion can be undone for a while before it is written.

## Boundaries

- The views here write memory through `useMemoryLibrary.ts`, not with calls of their own
- A source without an edit call is shown without editing controls

## Where to change

- Change how edits are saved, undone or reconciled with the stored memory: `src/frontend/features/memory/useMemoryLibrary.ts`
- Offer another memory-store plugin as a sidebar tool: `src/frontend/features/memory/snapMemoryView.tsx`
- Change the order of facts or where a new topic shows in the tree until memory is read again: `src/frontend/features/memory/memoryUtils.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`EditableText.tsx`](memory/EditableText.tsx.md)       | Text in the Memory window that becomes an input on click and saves in place. |
| [`MemoryLibrary.tsx`](memory/MemoryLibrary.tsx.md)     | A memory-store plugin as a library: an overview of its topics, and one topic as a page to edit. A source that takes no… |
| [`memoryUtils.ts`](memory/memoryUtils.ts.md)           | Pure helpers for the Memory window's topic tree and facts: flattening, naming, inserting and sorting. |
| [`snapMemoryView.tsx`](memory/snapMemoryView.tsx.md)   | Makes a memory-store plugin, whose content reads as topics with facts, a tool of the left sidebar, and the user's… |
| [`useMemoryLibrary.ts`](memory/useMemoryLibrary.ts.md) | State of the Memory window: reads topics and facts and writes the user's hand edits back in order. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
