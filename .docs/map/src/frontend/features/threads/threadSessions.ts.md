# `src/frontend/features/threads/threadSessions.ts`

React bindings of the Pi session lists (`@/lib/client`'s `state/sessionRows.ts`): the merged rows of a filter, kept…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/useResource.ts`](useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSessionRows`](#interface-useSessionRows) | function | ×3 | ×3 | The merged rows of `filter`, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:17-21` |
| [`useSessionStatuses`](#interface-useSessionStatuses) | function | ×2 | ×2 | The dot of every row in `rows`, keyed by row key. | `src/frontend/features/threads/threadSessions.ts:32-35` |
| [`useThreadSessionStatus`](#interface-useThreadSessionStatus) | function | ×1 | ×2 | The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. | `src/frontend/features/threads/threadSessions.ts:24-29` |

<a id="interface-useSessionRows"></a>

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:17-21` · function · ×3 files · ×3 uses

```ts
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null }
```

The merged rows of `filter`, newest first, kept live.

<a id="interface-useSessionStatuses"></a>

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:32-35` · function · ×2 files · ×2 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The dot of every row in `rows`, keyed by row key.

<a id="interface-useThreadSessionStatus"></a>

**`useThreadSessionStatus`** · `src/frontend/features/threads/threadSessions.ts:24-29` · function · ×1 files · ×2 uses

```ts
export function useThreadSessionStatus(threadId: string | null): SessionStatus
```

The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed.
