# `src/frontend/features/pi/session-page/NewsCard.tsx`

The news of a session on a card of its own, looking like an answer of the chat: it waits until the user closes it or…

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](snapSessionLog.tsx.md)
- [`src/frontend/features/threads/SessionHistory.tsx`](../../threads/SessionHistory.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](../../../hooks/useRefreshed.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NewsCard`](#interface-NewsCard) | function | ×1 | ×2 |  | `src/frontend/features/pi/session-page/NewsCard.tsx:38-69` |
| [`ReportCard`](#interface-ReportCard) | function | ×1 | ×2 |  | `src/frontend/features/pi/session-page/NewsCard.tsx:26-36` |
| [`useEnteredAt`](#interface-useEnteredAt) | function | ×1 | ×1 | When the user came to this tab: what is reported under their eyes, the agent's reply tells already. | `src/frontend/features/pi/session-page/NewsCard.tsx:72-82` |
| [`useSessionLog`](#interface-useSessionLog) | constant | ×1 | ×2 | Read anew while its tab is in front, and at once when `version` changes. | `src/frontend/features/pi/session-page/NewsCard.tsx:23-24` |

<a id="interface-NewsCard"></a>

**`NewsCard`** · `src/frontend/features/pi/session-page/NewsCard.tsx:38-69` · function · ×1 files · ×2 uses

```tsx
export function NewsCard({ threadId, reports }: { threadId: string; reports: SessionLogEntry[] })
```

<a id="interface-ReportCard"></a>

**`ReportCard`** · `src/frontend/features/pi/session-page/NewsCard.tsx:26-36` · function · ×1 files · ×2 uses

```tsx
export function ReportCard({ label, children }: { label: string; children: ReactNode })
```

<a id="interface-useEnteredAt"></a>

**`useEnteredAt`** · `src/frontend/features/pi/session-page/NewsCard.tsx:72-82` · function · ×1 files · ×1 uses

```tsx
export function useEnteredAt(): number
```

When the user came to this tab: what is reported under their eyes, the agent's reply tells already.

<a id="interface-useSessionLog"></a>

**`useSessionLog`** · `src/frontend/features/pi/session-page/NewsCard.tsx:23-24` · constant · ×1 files · ×2 uses

```tsx
export const useSessionLog
```

Read anew while its tab is in front, and at once when `version` changes.
