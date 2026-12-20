# `src/frontend/features/workbench/useDocumentChat.ts`

One file's chat as an agent thread (contract workbench-chat): which thread shows, the lead its first prompt owes, PDF…

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentChat`](#interface-DocumentChat) | interface | ×2 | ×3 | What `DocumentChat` and the chat's owner share about one file's chat thread. | `src/frontend/features/workbench/useDocumentChat.ts:23-38` |
| [`useDocumentChat`](#interface-useDocumentChat) | function | ×2 | ×2 | The chat of `path` (`openWorkbenchChat`): the thread `binding` names, else the file's active one, else a new one. | `src/frontend/features/workbench/useDocumentChat.ts:57-132` |
| [`DocumentChatBinding`](#interface-DocumentChatBinding) | interface | ×0 | ×0 | The thread a tab's item shows, for owners that keep it (a workbench or notebook item), and how the item learns another… | `src/frontend/features/workbench/useDocumentChat.ts:17-20` |

<a id="interface-DocumentChat"></a>

**`DocumentChat`** · `src/frontend/features/workbench/useDocumentChat.ts:23-38` · interface · ×2 files · ×3 uses

```ts
export interface DocumentChat
```

What `DocumentChat` and the chat's owner share about one file's chat thread.

<a id="interface-useDocumentChat"></a>

**`useDocumentChat`** · `src/frontend/features/workbench/useDocumentChat.ts:57-132` · function · ×2 files · ×2 uses

```ts
export function useDocumentChat(path: string, lead: (cwd: string) => string, binding?: DocumentChatBinding, enabled = true): DocumentChat
```

The chat of `path` (`openWorkbenchChat`): the thread `binding` names, else the file's active one, else a new one.

- The backend links every thread to `path`, so every device reopens the same thread and lists the same ones
- `lead(cwd)` names the file to a thread without a user message (`File:`, `Project:`, `Canvas:`), and once more to a thread `path` moved to (a renamed file, `markWorkbenchChatInformed`).
  A PDF's lead also names its extracted text (`Text: <path>`, G3), a LaTeX chat's the template sets (`Templates: <path>`); while a PDF's text is extracted the chat is `pending` and polls until it is ready
- A thread the item names that the user or the engine no longer has (404) falls back to the file's active one
- Nothing opens (no thread starts) while `enabled` is false, e.g. while a workbench's chat drawer is closed. A thread already open stays

<a id="interface-DocumentChatBinding"></a>

**`DocumentChatBinding`** · `src/frontend/features/workbench/useDocumentChat.ts:17-20` · interface · ×0 files · ×0 uses

```ts
export interface DocumentChatBinding
```

The thread a tab's item shows, for owners that keep it (a workbench or notebook item), and how the item learns another one.
