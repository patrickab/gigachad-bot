# `src/frontend/features/pi/useSessionWaves.ts`

Loads the factory work of one agent session: its waves, plans, agents and brainstorm, for the Factory panel.

A wave is a batch of tasks the agent factory runs together. The factory groups its work by the session that started it, and this hook asks for one session's share through the read all views share. Since a read takes seconds, the last answer is kept in the browser and shown until the first one arrives.

Consumes:
- The shared factory read of `waves.list` with the session as origin and `brief`, which parses, paces and reads only while the tab and page are visible
- The factory answer parser, for stored answers

Provides:
- The factory's answer unchanged, plus each task's coder model and a manual refresh
- `error` with the reason of the last failed read, while the last good list stays shown
- No list and no request for a null session id

Invariants:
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
- An empty answer is not stored, and removes what was stored for that session

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](useThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFactory`](#interface-SessionFactory) | type | ×2 | ×4 | The factory's part of a session's panel. | `src/frontend/features/pi/useSessionWaves.ts:30-42` |
| [`useSessionWaves`](#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`: the factory selects its waves and builds tree, agents, orchestrators and… | `src/frontend/features/pi/useSessionWaves.ts:108-156` |
| [`MAX_STORED_ANSWER_CHARS`](#interface-MAX_STORED_ANSWER_CHARS) | constant | ×0 | ×0 | A longer serialized answer is not stored: it would take a large share of `localStorage`'s quota. | `src/frontend/features/pi/useSessionWaves.ts:51` |
| [`MAX_STORED_SESSIONS`](#interface-MAX_STORED_SESSIONS) | constant | ×0 | ×0 | Answers stored at most: those of the sessions stored most recently. | `src/frontend/features/pi/useSessionWaves.ts:49` |
| [`TaskModels`](#interface-TaskModels) | type | ×0 | ×0 | The coder model of a task by task id, without its provider. | `src/frontend/features/pi/useSessionWaves.ts:17` |
| [`taskModels`](#interface-taskModels) | function | ×0 | ×0 | Each task's coder model (`provider/model` shown as `model`) from its coder's launch; a task without one is left out. | `src/frontend/features/pi/useSessionWaves.ts:20-27` |

<a id="interface-SessionFactory"></a>

**`SessionFactory`** · `src/frontend/features/pi/useSessionWaves.ts:30-42` · type · ×2 files · ×4 uses

```ts
export type SessionFactory
```

The factory's part of a session's panel.

<a id="interface-useSessionWaves"></a>

**`useSessionWaves`** · `src/frontend/features/pi/useSessionWaves.ts:108-156` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`: the factory selects its waves and builds tree, agents, orchestrators and plans.

- A null `sessionId` reads nothing and answers no list (`tree` null), e.g. a thread without an original Pi session
- Read on mount, and again on the backend's factory change notice and on a reopened notice socket
- Until the first read answers, the answer this browser last stored for the session (`localStorage`)
- A failed read, or one the parser rejects, keeps the last answer and is reported in `error` and with `console.error`
- `models`: the coder model of each task by task id, from the launches of the answer's coder agents (`agents.rows`)

<a id="interface-MAX_STORED_ANSWER_CHARS"></a>

**`MAX_STORED_ANSWER_CHARS`** · `src/frontend/features/pi/useSessionWaves.ts:51` · constant · ×0 files · ×0 uses

```ts
export const MAX_STORED_ANSWER_CHARS
```

A longer serialized answer is not stored: it would take a large share of `localStorage`'s quota.

<a id="interface-MAX_STORED_SESSIONS"></a>

**`MAX_STORED_SESSIONS`** · `src/frontend/features/pi/useSessionWaves.ts:49` · constant · ×0 files · ×0 uses

```ts
export const MAX_STORED_SESSIONS
```

Answers stored at most: those of the sessions stored most recently.

<a id="interface-TaskModels"></a>

**`TaskModels`** · `src/frontend/features/pi/useSessionWaves.ts:17` · type · ×0 files · ×0 uses

```ts
export type TaskModels
```

The coder model of a task by task id, without its provider.

<a id="interface-taskModels"></a>

**`taskModels`** · `src/frontend/features/pi/useSessionWaves.ts:20-27` · function · ×0 files · ×0 uses

```ts
export function taskModels(rows: readonly FactoryAgentRow[]): TaskModels
```

Each task's coder model (`provider/model` shown as `model`) from its coder's launch; a task without one is left out.
