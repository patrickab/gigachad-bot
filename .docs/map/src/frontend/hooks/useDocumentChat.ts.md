# `src/frontend/hooks/useDocumentChat.ts`

React hook that opens and tracks the agent chat thread belonging to one file, LaTeX project or canvas

A document can have its own agent chat, linked to its path by the backend, so a view that remembers no thread of its own opens the file's active one on any device. The desktop workbench and the phone's document chat share this hook to decide which thread shows, what the first prompt must say about the file (the lead), and when sending has to wait.

Consumes:
- The backend's workbench-chat contract: opening a path answers its thread, link, PDF text state and template folder
- The shared live thread of `liveThread`: its loaded transcript, imported history included, tells whether the thread holds a user message
- The shared lead rules that decide whether a thread still has to be told its file

Provides:
- The open thread, its error, and the lead lines the next prompt must start with, or none while that is unknown or the thread knows the file
- A pending flag that forbids sending while a PDF's text is still being extracted for a thread that may need it
- Switching to another thread of the file, and starting a new one on a chosen model

Invariants:
- The lead is known in the same render in which the live thread is loaded, which is what enables the composers, so no prompt goes out before it
- Whether the thread held a user message is kept from its first load per opened chat, so a command sent meanwhile leaves the lead owed
- Nothing opens while the hook is disabled, so a closed chat drawer never starts a thread
- After a lead was sent the owner has to report it, otherwise the next prompt carries it again

State:
- The shown chat, the first-load user-message answer, the last failure and the set of threads whose lead was sent live in component state
- The chosen thread id lives in the owner's binding when one is given, else in local state

Facts:
- The hook attaches the live thread itself while enabled, sharing one store with the chat view, so the transcript is downloaded once
- The chat is exposed before the transcript is read; a failed read shows in the chat view, not as the hook's error
- The binding's field is named after sessions but holds thread ids
- A bound thread that answers 404 falls back to the file's active thread
- PDF extraction is polled every 5 seconds, also while the page is hidden
- A lead for a moved file is also confirmed to the backend, so other devices do not repeat it

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/usePolling.ts`](usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](../features/mobile/workbench/DocumentChatSheet.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../features/workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../features/workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDocumentChat`](#interface-useDocumentChat) | function | ×3 | ×3 | The chat of `path` (`openWorkbenchChat`): the thread `binding` names, else the file's active one, else a new one. | `src/frontend/hooks/useDocumentChat.ts:83-160` |
| [`DocumentChat`](#interface-DocumentChat) | interface | ×2 | ×3 | What `DocumentChat` and the chat's owner share about one file's chat thread. | `src/frontend/hooks/useDocumentChat.ts:37-52` |
| [`openChatOn`](#interface-openChatOn) | function | ×1 | ×1 | Open the chat of `path` on `threadId`. One the user or the engine no longer has falls back to the file's active thread. | `src/frontend/hooks/useDocumentChat.ts:27-34` |
| [`DocumentChatBinding`](#interface-DocumentChatBinding) | interface | ×0 | ×0 | The thread a tab's item shows, for owners that keep it (a workbench or notebook item), and how the item learns another… | `src/frontend/hooks/useDocumentChat.ts:21-24` |

<a id="interface-useDocumentChat"></a>

**`useDocumentChat`** · `src/frontend/hooks/useDocumentChat.ts:83-160` · function · ×3 files · ×3 uses

```ts
export function useDocumentChat(path: string, lead: (cwd: string) => string, binding?: DocumentChatBinding, enabled = true): DocumentChat
```

The chat of `path` (`openWorkbenchChat`): the thread `binding` names, else the file's active one, else a new one.

- The backend links every thread to `path`, so every device reopens the same thread and lists the same ones
- `lead(cwd)`, given the folder the thread runs in (an attached one runs where it began), names the file to a thread without a user message (`File:`, `Project:`, `Canvas:`), and once more to a thread `path` moved to (a renamed file, `markWorkbenchChatInformed`).
  A PDF's lead also names its extracted text (`Text: <path>`, G3), a LaTeX chat's the template sets (`Templates: <path>`); while a PDF's text is extracted the chat is `pending` and polls until it is ready
- A thread the item names that the user or the engine no longer has (404) falls back to the file's active one
- Nothing opens (no thread starts) while `enabled` is false, e.g. while a workbench's chat drawer is closed. A thread already open stays

<a id="interface-DocumentChat"></a>

**`DocumentChat`** · `src/frontend/hooks/useDocumentChat.ts:37-52` · interface · ×2 files · ×3 uses

```ts
export interface DocumentChat
```

What `DocumentChat` and the chat's owner share about one file's chat thread.

<a id="interface-openChatOn"></a>

**`openChatOn`** · `src/frontend/hooks/useDocumentChat.ts:27-34` · function · ×1 files · ×1 uses

```ts
export async function openChatOn(path: string, threadId: string | undefined): Promise<OpenedWorkbenchChat>
```

Open the chat of `path` on `threadId`. One the user or the engine no longer has falls back to the file's active thread.

<a id="interface-DocumentChatBinding"></a>

**`DocumentChatBinding`** · `src/frontend/hooks/useDocumentChat.ts:21-24` · interface · ×0 files · ×0 uses

```ts
export interface DocumentChatBinding
```

The thread a tab's item shows, for owners that keep it (a workbench or notebook item), and how the item learns another one.
