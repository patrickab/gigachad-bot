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
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../hooks/useOutgoing.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkbenchChat`](#interface-WorkbenchChat) | function | ×2 | ×2 | The chat drawer of a workbench in the tab's file panel. Its header holds the thread's model and thinking controls, a… | `src/frontend/features/workbench/WorkbenchChat.tsx:83-96` |
| [`WorkbenchChatProps`](#interface-WorkbenchChatProps) | interface | ×2 | ×2 | What a workbench's owner hands its chat: the thread the tab's item shows, the drawer, the composer's commands and the… | `src/frontend/features/workbench/WorkbenchChat.tsx:19-28` |
| [`useWorkbenchChat`](#interface-useWorkbenchChat) | function | ×2 | ×2 | The chat linked to `key` (`useDocumentChat`), naming the file to a new thread with `lead(cwd)`, with quotes into its… | `src/frontend/features/workbench/WorkbenchChat.tsx:48-80` |
| [`WorkbenchChatState`](#interface-WorkbenchChatState) | interface | ×1 | ×1 | One workbench's chat and the text waiting to go into its composer draft. | `src/frontend/features/workbench/WorkbenchChat.tsx:31-42` |
| [`WorkbenchMainChat`](#interface-WorkbenchMainChat) | function | ×1 | ×1 | The chat as the tab's main view while its document shows in a window or panel: laid out like an agent thread's tab,… | `src/frontend/features/workbench/WorkbenchChat.tsx:99-125` |

<a id="interface-WorkbenchChat"></a>

**`WorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:83-96` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchChat({ state, drawerOpen, onDrawerOpenChange, modelProps }: Pick<WorkbenchChatProps, "drawerOpen" | "onDrawerOpenChange" | "modelProps"> & { state: WorkbenchChatState })
```

The chat drawer of a workbench in the tab's file panel. Its header holds the thread's model and thinking controls, a chat's dropdown and selector.

<a id="interface-WorkbenchChatProps"></a>

**`WorkbenchChatProps`** · `src/frontend/features/workbench/WorkbenchChat.tsx:19-28` · interface · ×2 files · ×2 uses

```tsx
export interface WorkbenchChatProps
```

What a workbench's owner hands its chat: the thread the tab's item shows, the drawer, the composer's commands and the chats' model catalog.

<a id="interface-useWorkbenchChat"></a>

**`useWorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:48-80` · function · ×2 files · ×2 uses

```tsx
export function useWorkbenchChat(key: string, lead: (cwd: string) => string, { chatSessionId, onChatSessionChange, drawerOpen, onDrawerOpenChange }: WorkbenchChatProps): WorkbenchChatState
```

The chat linked to `key` (`useDocumentChat`), naming the file to a new thread with `lead(cwd)`, with quotes into its draft. It opens only once the drawer is open, so browsing files starts no thread.

<a id="interface-WorkbenchChatState"></a>

**`WorkbenchChatState`** · `src/frontend/features/workbench/WorkbenchChat.tsx:31-42` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchChatState
```

One workbench's chat and the text waiting to go into its composer draft.

<a id="interface-WorkbenchMainChat"></a>

**`WorkbenchMainChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:99-125` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchMainChat({ state, modelProps }: { state: WorkbenchChatState; modelProps: PiCatalogProps })
```

The chat as the tab's main view while its document shows in a window or panel: laid out like an agent thread's tab, with the file's threads in the top bar.
