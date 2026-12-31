# `src/frontend/features/pi/session-page/News.tsx`

The news of a session: what was reported since the user last wrote, until they close it.

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/features/threads/SessionHistory.tsx`](../../threads/SessionHistory.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`News`](#interface-News) | function | ×2 | ×2 |  | `src/frontend/features/pi/session-page/News.tsx:14-38` |

<a id="interface-News"></a>

**`News`** · `src/frontend/features/pi/session-page/News.tsx:14-38` · function · ×2 files · ×2 uses

```tsx
export function News({ threadId, reports, className }: { threadId: string; reports: SessionLogEntry[]; className?: string })
```
