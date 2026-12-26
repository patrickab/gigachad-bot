# `src/frontend/features/factory/panel/useSessionWaves.ts`

Loads the factory work of one agent session: its waves as rows, active agents, cost and brainstorm reference.

A wave is a batch of tasks the agent factory runs together. The factory groups its work by the session that started it, and this hook asks for one session's share through the read all views share, for the top bar, the Factory panel and the phone's thread screen. Since a read takes time, the last answer is kept in the browser and shown until the first one arrives.

Consumes:
- The shared factory read of `waves.list` with the session as origin and only the parts shown, which parses, paces and reads only while the tab and page are visible
- The factory answer parser, for stored answers

Provides:
- The asked parts of the factory's answer unchanged, whether any answer is held, and a manual refresh
- `error` with the reason of the last failed read, while the last good list stays shown
- No list and no request for a null session id

Invariants:
- A view that needs another part of the answer adds it to the asked parts first: a part not asked for is absent
- A stored answer the parser rejects is never shown and is removed
- An answer is stored once, however many hooks of the session show it
- The browser cache stays bounded: the 3 most recently stored sessions, at most 500,000 characters each. An unbounded one filled `localStorage` until drafts could not be saved

State:
- `localStorage`: one answer per session under `gigachad:session-waves:`, and the order of sessions under `gigachad:session-waves-recent`

Facts:
- Reads go on while the Factory panel is closed: the top bar's agent count and cost come from them
- Stored answers are recognised by object identity: a test stub must answer a new object per call, as a parsed response does
- Old cache entries are dropped before the new one is written, so it finds room; a failed write costs only the early display
- A session is a factory session exactly when its brainstorm reference is not null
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

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../../pi/useThreadWork.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFactory`](#interface-SessionFactory) | interface | ×2 | ×6 | The factory's part of a session's panel. | `src/frontend/features/factory/panel/useSessionWaves.ts:19-32` |
| [`useSessionWaves`](#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, as the factory selected and computed it. | `src/frontend/features/factory/panel/useSessionWaves.ts:107-123` |
| [`MAX_STORED_ANSWER_CHARS`](#interface-MAX_STORED_ANSWER_CHARS) | constant | ×0 | ×0 | A longer serialized answer is not stored: it would take a large share of `localStorage`'s quota. | `src/frontend/features/factory/panel/useSessionWaves.ts:41` |
| [`MAX_STORED_SESSIONS`](#interface-MAX_STORED_SESSIONS) | constant | ×0 | ×0 | Answers stored at most: those of the sessions stored most recently. | `src/frontend/features/factory/panel/useSessionWaves.ts:39` |

<a id="interface-SessionFactory"></a>

**`SessionFactory`** · `src/frontend/features/factory/panel/useSessionWaves.ts:19-32` · interface · ×2 files · ×6 uses

```ts
export interface SessionFactory
```

The factory's part of a session's panel.

<a id="interface-useSessionWaves"></a>

**`useSessionWaves`** · `src/frontend/features/factory/panel/useSessionWaves.ts:107-123` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`, as the factory selected and computed it.

- A null `sessionId` reads nothing (`isRead` false), e.g. a thread without an original Pi session
- Kept current while the app tab is in front and the page is visible, also with the panel closed: the top bar shows it too
- Until the first read answers, the answer this browser last stored for the session (`localStorage`)
- A failed read, or one the parser rejects, keeps the last answer and is reported in `error`

<a id="interface-MAX_STORED_ANSWER_CHARS"></a>

**`MAX_STORED_ANSWER_CHARS`** · `src/frontend/features/factory/panel/useSessionWaves.ts:41` · constant · ×0 files · ×0 uses

```ts
export const MAX_STORED_ANSWER_CHARS
```

A longer serialized answer is not stored: it would take a large share of `localStorage`'s quota.

<a id="interface-MAX_STORED_SESSIONS"></a>

**`MAX_STORED_SESSIONS`** · `src/frontend/features/factory/panel/useSessionWaves.ts:39` · constant · ×0 files · ×0 uses

```ts
export const MAX_STORED_SESSIONS
```

Answers stored at most: those of the sessions stored most recently.
