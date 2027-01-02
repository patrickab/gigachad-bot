# `src/frontend/features/workbench/WorkbenchChat.tsx`

A workbench's chat: the file's thread, quotes and messages sent into it, and the chat as the tab's main view.

The workbenches take their chat state from here, whether they show it in a panel beside the document or in place of it. A document opened from an agent thread shows that thread, without making it the document's chat until a message is sent from here.

Consumes:
- The chat of a file or project (`hooks/useDocumentChat`)
- The thread id the tab remembers, and the agent thread the document was opened from
- The agent tab's thread view and the session menu

Provides:
- Quoting text puts it into the message draft and brings the chat into view
- Sending a text to the shown thread, which answers whether the thread took it
- The id of the shown thread, opening one when there is none
- An origin thread is shown until the item has a chat; the first message sent from here attaches it to the document
- The chat as the tab's main view, with its model controls and session menu in the top bar

Invariants:
- While the document only visits its origin thread, no thread is started for it
- Each quote gets a new id, so quoting the same text twice inserts it twice

Facts:
- A page reload shows the same thread again, because the owner's tab keeps its id
- An origin thread found deleted is dropped, and the document gets the chat of any other file
- The first lines naming the file that a thread still owes are also offered to the thread's own tab, so whichever message goes out first carries them

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchNotes.tsx`](WorkbenchNotes.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../hooks/useOutgoing.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/DocumentFrame.tsx`](DocumentFrame.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkbenchChatProps`](#interface-WorkbenchChatProps) | interface | ×3 | ×3 |  | `src/frontend/features/workbench/WorkbenchChat.tsx:19-26` |
| [`WorkbenchChatState`](#interface-WorkbenchChatState) | interface | ×3 | ×3 |  | `src/frontend/features/workbench/WorkbenchChat.tsx:36-49` |
| [`useWorkbenchChat`](#interface-useWorkbenchChat) | function | ×3 | ×3 | The chat linked to `key`, a new thread gets `lead(cwd)`. `place` tells where it can be away. | `src/frontend/features/workbench/WorkbenchChat.tsx:115-149` |
| [`ShownThread`](#interface-ShownThread) | interface | ×1 | ×3 | A thread as a workbench shows it, and the lines its next message starts with. | `src/frontend/features/workbench/WorkbenchChat.tsx:29-34` |
| [`WorkbenchChat`](#interface-WorkbenchChat) | function | ×1 | ×1 | The chat as the tab's main view, its controls in the top bar. | `src/frontend/features/workbench/WorkbenchChat.tsx:152-178` |
| [`ChatPlace`](#interface-ChatPlace) | interface | ×0 | ×0 | Where a document keeps its chat. `open` brings it into view and answers whether it came. | `src/frontend/features/workbench/WorkbenchChat.tsx:52-55` |

<a id="interface-WorkbenchChatProps"></a>

**`WorkbenchChatProps`** · `src/frontend/features/workbench/WorkbenchChat.tsx:19-26` · interface · ×3 files · ×3 uses

```tsx
export interface WorkbenchChatProps
```

<a id="interface-WorkbenchChatState"></a>

**`WorkbenchChatState`** · `src/frontend/features/workbench/WorkbenchChat.tsx:36-49` · interface · ×3 files · ×3 uses

```tsx
export interface WorkbenchChatState
```

<a id="interface-useWorkbenchChat"></a>

**`useWorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:115-149` · function · ×3 files · ×3 uses

```tsx
export function useWorkbenchChat(key: string, lead: (cwd: string) => string, { chatSessionId, onChatSessionChange, originThread: openedFrom }: Omit<WorkbenchChatProps, "modelProps">, place: ChatPlace = ALWAYS_IN_VIEW): WorkbenchChatState
```

The chat linked to `key`, a new thread gets `lead(cwd)`. `place` tells where it can be away.

<a id="interface-ShownThread"></a>

**`ShownThread`** · `src/frontend/features/workbench/WorkbenchChat.tsx:29-34` · interface · ×1 files · ×3 uses

```tsx
export interface ShownThread
```

A thread as a workbench shows it, and the lines its next message starts with.

<a id="interface-WorkbenchChat"></a>

**`WorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:152-178` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchChat({ state, modelProps }: { state: WorkbenchChatState; modelProps: PiCatalogProps })
```

The chat as the tab's main view, its controls in the top bar.

<a id="interface-ChatPlace"></a>

**`ChatPlace`** · `src/frontend/features/workbench/WorkbenchChat.tsx:52-55` · interface · ×0 files · ×0 uses

```tsx
export interface ChatPlace
```

Where a document keeps its chat. `open` brings it into view and answers whether it came.
