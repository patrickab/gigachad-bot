# `src/frontend/features/memory`

The Memory window: where the user reads and corrects what the assistant remembers about them, sorted by topic.

The assistant's long-term memory of the user is a tree of topics, each with a one-line description and a list of facts, kept on the host and reached through the backend. This window, opened from the sidebar, lets the user check it and edit, add or delete entries by hand.

The app mounts `MemoryViewer.tsx`, which loads the window's code only while it is open. `MemoryWindow.tsx` switches between the topic tree and one open topic, and both hand every edit to `useMemoryLibrary.ts`. That hook shows the edit at once, writes edits to the backend one after another, and reads the view again when none is waiting. A failed write, such as a conflict with a change made elsewhere, appears as an error and its edit disappears with that read; deletions can be undone for a while before they are written.

## Boundaries

- The rest of the app opens and closes the window through the provider in `MemoryViewerContext.tsx`, which must be above every user of it
- In the frontend, only `useMemoryLibrary.ts` reads and writes memory; the views hand their edits to it. Agents change the same memory through their own tools

## Where to change

- Change how edits are saved, undone or reconciled with the stored memory: `src/frontend/features/memory/useMemoryLibrary.ts`
- Change the order of facts or where a new topic shows in the tree until memory is read again: `src/frontend/features/memory/memoryUtils.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`EditableText.tsx`](memory/EditableText.tsx.md)       | Text in the Memory window that becomes an input on click and saves in place. |
| [`MemoryLibrary.tsx`](memory/MemoryLibrary.tsx.md)     | A memory-store plugin as a library: the overview of its topics, one per line, a topic with subtopics as a section… |
| [`memoryUtils.ts`](memory/memoryUtils.ts.md)           | Pure helpers for the Memory window's topic tree and facts: flattening, naming, inserting and sorting. |
| [`snapMemoryView.tsx`](memory/snapMemoryView.tsx.md)   | The adapter that makes a memory-store plugin a tool of the left sidebar, and the user's memory, the first of them. |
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
