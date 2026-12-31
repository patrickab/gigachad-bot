# `src/frontend/lib/domain/historyFile.ts`

Splits and builds the identifier of a saved chat: its file name, preceded by the project's slug for a project chat

Consumes:
- Chat identifiers of the form `slug/filename` or a bare file name

Provides:
- The rule for how a project is encoded in a chat identifier; the backend, the sidebar's project tree and the tab relocation each apply it on their own

Invariants:
- Building is the inverse of parsing: both must change together

Facts:
- Only the first segment is the slug; further slashes stay in the file name

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/mobile/chat/newChat.ts`](../../features/mobile/chat/newChat.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../../features/mobile/chat/useChatSession.ts.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](../../features/navigation/useDeleteChat.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](../client/api/projects.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseHistoryFile`](#interface-parseHistoryFile) | function | ×7 | ×10 | A bare filename has no slug. | `src/frontend/lib/domain/historyFile.ts:4-10` |
| [`buildHistoryFile`](#interface-buildHistoryFile) | function | ×2 | ×2 |  | `src/frontend/lib/domain/historyFile.ts:12-14` |

<a id="interface-parseHistoryFile"></a>

**`parseHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:4-10` · function · ×7 files · ×10 uses

```ts
export function parseHistoryFile(historyFile: string): { slug: string | null; filename: string }
```

A bare filename has no slug.

<a id="interface-buildHistoryFile"></a>

**`buildHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:12-14` · function · ×2 files · ×2 uses

```ts
export function buildHistoryFile(filename: string, slug: string | null): string
```
