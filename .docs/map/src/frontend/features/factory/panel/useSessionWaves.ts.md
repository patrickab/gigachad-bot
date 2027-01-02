# `src/frontend/features/factory/panel/useSessionWaves.ts`

Loads the factory work of one agent session: its waves as rows, active agents, cost and brainstorm

A wave is a batch of tasks the agent factory runs together, grouped by the session that started it. This hook asks for one session's share through the read all views share, and keeps the last answer in the browser to show until the first one arrives, since a read takes time.

Consumes:
- The shared factory read of `waves.list` for the session with only the parts its readers show
- The factory answer parser, for stored answers

Provides:
- The asked parts of the factory's answer, whether any answer is held, and a manual refresh
- `error` with the reason of the last failed read, while the last good list stays shown
- No list and no request for a null session id

Invariants:
- A view that needs another part of the answer adds it to the asked parts first: a part not asked for is absent
- A stored answer the parser rejects is not shown and is removed
- An answer is stored once, however many hooks of the session show it
- The browser cache stays bounded: an unbounded one filled `localStorage` until drafts could not be saved

State:
- `localStorage`: one answer per session under `gigachad:session-waves:`, and the order of sessions under `gigachad:session-waves-recent`

Facts:
- Only the shown parts are asked for, because the full `waves.list` answer of a long session is megabytes and is read again on each notice
- Stored answers are recognised by object identity: a test stub must answer a new object per call
- Old cache entries are dropped before the new one is written, so it finds room; a failed write costs only the early display
- An answer without waves, active agents, cost and brainstorm is not stored, and removes what was stored for that session

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/threads/useThreadWork.ts`](../../threads/useThreadWork.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFactory`](#interface-SessionFactory) | interface | ×1 | ×6 |  | `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` |
| [`useSessionWaves`](#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi… | `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` |
| [`MAX_STORED_ANSWER_CHARS`](#interface-MAX_STORED_ANSWER_CHARS) | constant | ×0 | ×0 |  | `src/frontend/features/factory/panel/useSessionWaves.ts:31` |
| [`MAX_STORED_SESSIONS`](#interface-MAX_STORED_SESSIONS) | constant | ×0 | ×0 | Both bounds keep `localStorage` free for drafts and other state | `src/frontend/features/factory/panel/useSessionWaves.ts:30` |

<a id="interface-SessionFactory"></a>

**`SessionFactory`** · `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` · interface · ×1 files · ×6 uses

```ts
export interface SessionFactory
```

<a id="interface-useSessionWaves"></a>

**`useSessionWaves`** · `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi session, reads nothing.

<a id="interface-MAX_STORED_ANSWER_CHARS"></a>

**`MAX_STORED_ANSWER_CHARS`** · `src/frontend/features/factory/panel/useSessionWaves.ts:31` · constant · ×0 files · ×0 uses

```ts
export const MAX_STORED_ANSWER_CHARS
```

<a id="interface-MAX_STORED_SESSIONS"></a>

**`MAX_STORED_SESSIONS`** · `src/frontend/features/factory/panel/useSessionWaves.ts:30` · constant · ×0 files · ×0 uses

```ts
export const MAX_STORED_SESSIONS
```

Both bounds keep `localStorage` free for drafts and other state
