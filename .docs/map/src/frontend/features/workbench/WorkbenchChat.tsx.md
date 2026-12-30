# `src/frontend/features/workbench/WorkbenchChat.tsx`

The chat drawer of a workbench, including putting quoted lines from the editor into the message draft.

Consumes:
- The chat state of a file or project, and the thread id the tab remembers

Provides:
- Quoting text opens the drawer if it is closed
- A page reload shows the same thread again, because the owner's tab keeps its id

Invariants:
- The chat opens only once the drawer is open, which it is at first in every tab; browsing files starts no thread only after the user closed it
- Each quote gets a new id, so quoting the same text twice inserts it twice

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/arrangement.ts`](arrangement.ts.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../hooks/useOutgoing.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkbenchChat`](#interface-WorkbenchChat) | function | ×3 | ×3 | The chat in its place: the tab's main view or the left sidebar. | `src/frontend/features/workbench/WorkbenchChat.tsx:149-153` |
| [`WorkbenchChatProps`](#interface-WorkbenchChatProps) | interface | ×3 | ×3 |  | `src/frontend/features/workbench/WorkbenchChat.tsx:20-28` |
| [`useWorkbenchChat`](#interface-useWorkbenchChat) | function | ×3 | ×3 | The chat linked to `key`, a new thread gets `lead(cwd)`. | `src/frontend/features/workbench/WorkbenchChat.tsx:109-144` |
| [`WorkbenchChatState`](#interface-WorkbenchChatState) | interface | ×2 | ×2 |  | `src/frontend/features/workbench/WorkbenchChat.tsx:38-51` |
| [`ChatPlace`](#interface-ChatPlace) | type | ×1 | ×1 |  | `src/frontend/features/workbench/WorkbenchChat.tsx:146` |
| [`ShownThread`](#interface-ShownThread) | interface | ×1 | ×2 | A thread as a workbench shows it, and the lines its next message starts with. | `src/frontend/features/workbench/WorkbenchChat.tsx:31-36` |

<a id="interface-WorkbenchChat"></a>

**`WorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:149-153` · function · ×3 files · ×3 uses

```tsx
export function WorkbenchChat({ state, place, modelProps }: Pick<WorkbenchChatProps, "modelProps"> & { state: WorkbenchChatState; place: ChatPlace })
```

The chat in its place: the tab's main view or the left sidebar.

<a id="interface-WorkbenchChatProps"></a>

**`WorkbenchChatProps`** · `src/frontend/features/workbench/WorkbenchChat.tsx:20-28` · interface · ×3 files · ×3 uses

```tsx
export interface WorkbenchChatProps
```

<a id="interface-useWorkbenchChat"></a>

**`useWorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:109-144` · function · ×3 files · ×3 uses

```tsx
export function useWorkbenchChat(key: string, lead: (cwd: string) => string, { chatSessionId, onChatSessionChange, originThread: openedFrom, places }: WorkbenchChatProps): WorkbenchChatState
```

The chat linked to `key`, a new thread gets `lead(cwd)`.

<a id="interface-WorkbenchChatState"></a>

**`WorkbenchChatState`** · `src/frontend/features/workbench/WorkbenchChat.tsx:38-51` · interface · ×2 files · ×2 uses

```tsx
export interface WorkbenchChatState
```

<a id="interface-ChatPlace"></a>

**`ChatPlace`** · `src/frontend/features/workbench/WorkbenchChat.tsx:146` · type · ×1 files · ×1 uses

```tsx
export type ChatPlace
```

<a id="interface-ShownThread"></a>

**`ShownThread`** · `src/frontend/features/workbench/WorkbenchChat.tsx:31-36` · interface · ×1 files · ×2 uses

```tsx
export interface ShownThread
```

A thread as a workbench shows it, and the lines its next message starts with.
