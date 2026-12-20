# `src/frontend/lib/domain/historyFile.ts`

Split `slug/filename` (project chat) into parts. A bare filename has no slug.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../../features/mobile/chat/useChatSession.ts.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../features/navigation/TabManager.tsx.md)
- [`src/frontend/lib/client/api/projects.ts`](../client/api/projects.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseHistoryFile`](#interface-parseHistoryFile) | function | ×5 | ×6 | Split `slug/filename` (project chat) into parts. A bare filename has no slug. | `src/frontend/lib/domain/historyFile.ts:2-8` |
| [`buildHistoryFile`](#interface-buildHistoryFile) | function | ×1 | ×1 | Inverse of `parseHistoryFile`. | `src/frontend/lib/domain/historyFile.ts:11-13` |

<a id="interface-parseHistoryFile"></a>

**`parseHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:2-8` · function · ×5 files · ×6 uses

```ts
export function parseHistoryFile(historyFile: string): { slug: string | null; filename: string }
```

Split `slug/filename` (project chat) into parts. A bare filename has no slug.

<a id="interface-buildHistoryFile"></a>

**`buildHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function buildHistoryFile(filename: string, slug: string | null): string
```

Inverse of `parseHistoryFile`.
