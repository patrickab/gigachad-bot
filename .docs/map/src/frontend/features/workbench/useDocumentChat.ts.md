# `src/frontend/features/workbench/useDocumentChat.ts`

?

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentChat`](#interface-DocumentChat) | interface | ×2 | ×3 | What `DocumentChat` and the chat's owner share about one file's Pi chat. | `src/frontend/features/workbench/useDocumentChat.ts:19-34` |
| [`useDocumentChat`](#interface-useDocumentChat) | function | ×2 | ×2 | The Pi `document` chat of `path` (`openWorkbenchChat`): the session `binding` names, else the file's active one, else a… | `src/frontend/features/workbench/useDocumentChat.ts:45-124` |
| [`DocumentChatBinding`](#interface-DocumentChatBinding) | interface | ×0 | ×0 | The session a tab's item shows, for owners that keep it (a workbench or notebook item), and how the item learns another… | `src/frontend/features/workbench/useDocumentChat.ts:13-16` |

<a id="interface-DocumentChat"></a>

**`DocumentChat`** · `src/frontend/features/workbench/useDocumentChat.ts:19-34` · interface · ×2 files · ×3 uses

```ts
export interface DocumentChat
```

What `DocumentChat` and the chat's owner share about one file's Pi chat.

<a id="interface-useDocumentChat"></a>

**`useDocumentChat`** · `src/frontend/features/workbench/useDocumentChat.ts:45-124` · function · ×2 files · ×2 uses

```ts
export function useDocumentChat(path: string, lead: (cwd: string) => string, binding?: DocumentChatBinding, enabled = true): DocumentChat
```

The Pi `document` chat of `path` (`openWorkbenchChat`): the session `binding` names, else the file's active one, else a new one.

- The backend links every session to `path`, so every device reopens the same session and lists the same ones
- `lead(cwd)` names the file to a new session (`File:`, `Project:`, `Canvas:`), and once more to a session `path` moved to (a renamed file, `markWorkbenchChatInformed`).
  A PDF's lead also names its extracted text (`Text: <path>`, G3); while that is extracted the chat is `pending` and polls until it is ready
- A session the item names that pi-host no longer has (404) falls back to the file's active one
- Nothing opens (no Pi child starts) while `enabled` is false, e.g. while a workbench's chat drawer is closed. A session already open stays

<a id="interface-DocumentChatBinding"></a>

**`DocumentChatBinding`** · `src/frontend/features/workbench/useDocumentChat.ts:13-16` · interface · ×0 files · ×0 uses

```ts
export interface DocumentChatBinding
```

The session a tab's item shows, for owners that keep it (a workbench or notebook item), and how the item learns another one.
