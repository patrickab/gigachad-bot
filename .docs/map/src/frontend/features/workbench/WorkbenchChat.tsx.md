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
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../hooks/useOutgoing.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkbenchChat`](#interface-WorkbenchChat) | function | ×2 | ×2 |  | `src/frontend/features/workbench/WorkbenchChat.tsx:75-88` |
| [`WorkbenchChatProps`](#interface-WorkbenchChatProps) | interface | ×2 | ×2 |  | `src/frontend/features/workbench/WorkbenchChat.tsx:17-26` |
| [`useWorkbenchChat`](#interface-useWorkbenchChat) | function | ×2 | ×2 | The chat linked to `key`, a new thread gets `lead(cwd)`. It opens only once the drawer is open, so browsing starts no… | `src/frontend/features/workbench/WorkbenchChat.tsx:44-73` |
| [`WorkbenchChatState`](#interface-WorkbenchChatState) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/WorkbenchChat.tsx:28-39` |
| [`WorkbenchMainChat`](#interface-WorkbenchMainChat) | function | ×1 | ×1 | The chat as the tab's main view while its document shows in a window or panel. | `src/frontend/features/workbench/WorkbenchChat.tsx:91-117` |

<a id="interface-WorkbenchChat"></a>

**`WorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:75-88` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchChat({ state, drawerOpen, onDrawerOpenChange, modelProps }: Pick<WorkbenchChatProps, "drawerOpen" | "onDrawerOpenChange" | "modelProps"> & { state: WorkbenchChatState })
```

<a id="interface-WorkbenchChatProps"></a>

**`WorkbenchChatProps`** · `src/frontend/features/workbench/WorkbenchChat.tsx:17-26` · interface · ×2 files · ×2 uses

```tsx
export interface WorkbenchChatProps
```

<a id="interface-useWorkbenchChat"></a>

**`useWorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:44-73` · function · ×2 files · ×2 uses

```tsx
export function useWorkbenchChat(key: string, lead: (cwd: string) => string, { chatSessionId, onChatSessionChange, drawerOpen, onDrawerOpenChange }: WorkbenchChatProps): WorkbenchChatState
```

The chat linked to `key`, a new thread gets `lead(cwd)`. It opens only once the drawer is open, so browsing starts no thread.

<a id="interface-WorkbenchChatState"></a>

**`WorkbenchChatState`** · `src/frontend/features/workbench/WorkbenchChat.tsx:28-39` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchChatState
```

<a id="interface-WorkbenchMainChat"></a>

**`WorkbenchMainChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:91-117` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchMainChat({ state, modelProps }: { state: WorkbenchChatState; modelProps: PiCatalogProps })
```

The chat as the tab's main view while its document shows in a window or panel.
