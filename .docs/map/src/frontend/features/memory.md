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

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`EditableText.tsx`](memory/EditableText.tsx.md)               | Text in the Memory window that becomes an input on click and saves in place. |
| [`MemoryChrome.tsx`](memory/MemoryChrome.tsx.md)               | Small shared pieces of the Memory window: its loading indicator and the header that leads back to the topic list. |
| [`MemoryPage.tsx`](memory/MemoryPage.tsx.md)                   | An open topic in the Memory window: its description and facts, which the user edits, adds and deletes in place. |
| [`MemoryViewer.tsx`](memory/MemoryViewer.tsx.md)               | Mounts the Memory window when it is open and loads its code only then. |
| [`MemoryViewerContext.tsx`](memory/MemoryViewerContext.tsx.md) | Shares whether the Memory window is open, so any part of the app can open or close it. |
| [`MemoryWindow.tsx`](memory/MemoryWindow.tsx.md)               | The window where the user reads and hand-edits what the assistant remembers about them, by topic. |
| [`Overview.tsx`](memory/Overview.tsx.md)                       | The Memory window's start view: the tree of remembered topics and the form that creates a new one. |
| [`memoryUtils.ts`](memory/memoryUtils.ts.md)                   | Pure helpers for the Memory window's topic tree and facts: flattening, naming, inserting and sorting. |
| [`useMemoryLibrary.ts`](memory/useMemoryLibrary.ts.md)         | State of the Memory window: reads topics and facts and writes the user's hand edits back in order. |

## Entry points

- [`src/frontend/features/memory/MemoryWindow.tsx`](memory/MemoryWindow.tsx.md) — Memory window

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/navigation/`](navigation.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryViewer`](memory/MemoryViewer.tsx.md#interface-MemoryViewer) | function | ×1 | ×1 |  | `src/frontend/features/memory/MemoryViewer.tsx:12-15` |
| [`MemoryViewerProvider`](memory/MemoryViewerContext.tsx.md#interface-MemoryViewerProvider) | function | ×1 | ×2 | Owns whether the central memory window is open. | `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` |
| [`useMemoryViewer`](memory/MemoryViewerContext.tsx.md#interface-useMemoryViewer) | function | ×1 | ×1 |  | `src/frontend/features/memory/MemoryViewerContext.tsx:14-16` |

**`MemoryViewer`** · `src/frontend/features/memory/MemoryViewer.tsx:12-15` · function · ×1 files · ×1 uses

```tsx
export function MemoryViewer()
```

**`MemoryViewerProvider`** · `src/frontend/features/memory/MemoryViewerContext.tsx:19-26` · function · ×1 files · ×2 uses

```tsx
export function MemoryViewerProvider({ children }: { children: ReactNode })
```

Owns whether the central memory window is open.

**`useMemoryViewer`** · `src/frontend/features/memory/MemoryViewerContext.tsx:14-16` · function · ×1 files · ×1 uses

```tsx
export function useMemoryViewer(): MemoryViewerContextState
```
