# `src/frontend/features/learn/useLearnSessions.ts`

The learn sessions, read on start, on focus and every 15 s while useful.

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/learn/LearnProvider.tsx`](LearnProvider.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnSessions`](#interface-LearnSessions) | interface | ×1 | ×2 |  | `src/frontend/features/learn/useLearnSessions.ts:9-27` |
| [`useLearnSessions`](#interface-useLearnSessions) | function | ×1 | ×1 | The learn sessions, read while `enabled` (host logins with a LearnHarness): on start and on focus, and every 15 s while… | `src/frontend/features/learn/useLearnSessions.ts:34-119` |

<a id="interface-LearnSessions"></a>

**`LearnSessions`** · `src/frontend/features/learn/useLearnSessions.ts:9-27` · interface · ×1 files · ×2 uses

```ts
export interface LearnSessions
```

<a id="interface-useLearnSessions"></a>

**`useLearnSessions`** · `src/frontend/features/learn/useLearnSessions.ts:34-119` · function · ×1 files · ×1 uses

```ts
export function useLearnSessions(enabled: boolean, watching: boolean): LearnSessions
```

The learn sessions, read while `enabled` (host logins with a LearnHarness): on start and on focus, and every 15 s
while it is useful: the page is visible, LearnHarness answered the last read, and the user is `watching` the learn
frame (sessions start and get renamed there) or a session is busy (its turn is still running).
