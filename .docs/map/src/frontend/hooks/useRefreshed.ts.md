# `src/frontend/hooks/useRefreshed.ts`

Polls a backend value that nothing announces changes of and reports why a read failed.

Consumes:
- The shared polling hook

Provides:
- The latest value and error while active; a failure keeps the earlier value of the same key, a success clears the error
- A changed version reads again at once; another key shows nothing of the former one

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/usePolling.ts`](usePolling.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../features/mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/BriefingPanel.tsx`](../features/pi/session-page/BriefingPanel.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../features/pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](../features/zettelkasten/useZettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRefreshed`](#interface-useRefreshed) | function | ×5 | ×8 | Polls `read` while `active`. A failure keeps the earlier value of the same `key`; `error` is null once a read succeeds. | `src/frontend/hooks/useRefreshed.ts:20-31` |

<a id="interface-useRefreshed"></a>

**`useRefreshed`** · `src/frontend/hooks/useRefreshed.ts:20-31` · function · ×5 files · ×8 uses

```ts
export function useRefreshed<T>(key: string, read: (signal: AbortSignal) => Promise<T>, { intervalMs, active, version = 0, refreshOnFocus, fallback }: RefreshedOptions): { value: T | undefined; error: string | null }
```

Polls `read` while `active`. A failure keeps the earlier value of the same `key`; `error` is null once a read succeeds.
