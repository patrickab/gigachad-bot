# `src/frontend/features/workbench/WorkbenchChat.tsx`

?

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/useDocumentChat.ts`](useDocumentChat.ts.md)

## Imported by

- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkbenchChat`](#interface-WorkbenchChat) | function | ×2 | ×2 | The chat drawer of a workbench in the tab's file panel. Its header holds the session's model and thinking controls, a… | `src/frontend/features/workbench/WorkbenchChat.tsx:44-56` |
| [`WorkbenchChatProps`](#interface-WorkbenchChatProps) | interface | ×2 | ×2 | What a workbench's owner hands its chat: the session the tab's item shows, the drawer, the composer's commands and the… | `src/frontend/features/workbench/WorkbenchChat.tsx:10-17` |
| [`useWorkbenchChat`](#interface-useWorkbenchChat) | function | ×2 | ×2 | The Pi chat linked to `key` (`useDocumentChat`), naming the file to a new session with `lead(cwd)`, with quotes into… | `src/frontend/features/workbench/WorkbenchChat.tsx:32-41` |
| [`WorkbenchChatState`](#interface-WorkbenchChatState) | interface | ×0 | ×0 | One workbench's chat and the text waiting to go into its composer draft. | `src/frontend/features/workbench/WorkbenchChat.tsx:20-26` |

<a id="interface-WorkbenchChat"></a>

**`WorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:44-56` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchChat({ state, drawerOpen, onDrawerOpenChange, modelProps }: Pick<WorkbenchChatProps, "drawerOpen" | "onDrawerOpenChange" | "modelProps"> & { state: WorkbenchChatState })
```

The chat drawer of a workbench in the tab's file panel. Its header holds the session's model and thinking controls, a chat's dropdown and selector.

<a id="interface-WorkbenchChatProps"></a>

**`WorkbenchChatProps`** · `src/frontend/features/workbench/WorkbenchChat.tsx:10-17` · interface · ×2 files · ×2 uses

```tsx
export interface WorkbenchChatProps
```

What a workbench's owner hands its chat: the session the tab's item shows, the drawer, the composer's commands and the chats' model catalog.

<a id="interface-useWorkbenchChat"></a>

**`useWorkbenchChat`** · `src/frontend/features/workbench/WorkbenchChat.tsx:32-41` · function · ×2 files · ×2 uses

```tsx
export function useWorkbenchChat(key: string, lead: (cwd: string) => string, { chatSessionId, onChatSessionChange, drawerOpen, onDrawerOpenChange }: WorkbenchChatProps): WorkbenchChatState
```

The Pi chat linked to `key` (`useDocumentChat`), naming the file to a new session with `lead(cwd)`, with quotes into its draft. It opens only once the drawer is open, so browsing files starts no Pi child.

<a id="interface-WorkbenchChatState"></a>

**`WorkbenchChatState`** · `src/frontend/features/workbench/WorkbenchChat.tsx:20-26` · interface · ×0 files · ×0 uses

```tsx
export interface WorkbenchChatState
```

One workbench's chat and the text waiting to go into its composer draft.
