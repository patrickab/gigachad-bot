# `src/frontend/hooks/useBusyCount.ts`

React hook that reports busy while at least one of several overlapping async tasks is running

Provides:
- Busy stays true until every tracked task has settled, whether it resolved or threw
- The tracked task's result or failure passes through to the caller unchanged

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../app/_components/useTabChat.ts.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useBusyCount`](#interface-useBusyCount) | function | ×2 | ×2 |  | `src/frontend/hooks/useBusyCount.ts:6-17` |

<a id="interface-useBusyCount"></a>

**`useBusyCount`** · `src/frontend/hooks/useBusyCount.ts:6-17` · function · ×2 files · ×2 uses

```ts
export function useBusyCount(): { busy: boolean; track: <T>(work: () => Promise<T>) => Promise<T> }
```
