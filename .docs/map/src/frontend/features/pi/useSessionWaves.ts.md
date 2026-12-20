# `src/frontend/features/pi/useSessionWaves.ts`

The data of a factory session's panel (a Pi session or an agent thread, by its id as the factory's origin). Consumes…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/factoryChanges.ts`](../../lib/backend/factoryChanges.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](useThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFactory`](#interface-SessionFactory) | type | ×2 | ×3 | The factory's part of a session's panel. | `src/frontend/features/pi/useSessionWaves.ts:30-42` |
| [`useSessionWaves`](#interface-useSessionWaves) | function | ×1 | ×2 | The factory's part of session `sessionId`: the factory selects its waves and builds tree, agents, orchestrators and… | `src/frontend/features/pi/useSessionWaves.ts:110-159` |
| [`MAX_STORED_ANSWER_CHARS`](#interface-MAX_STORED_ANSWER_CHARS) | constant | ×0 | ×0 | A longer serialized answer is not stored: it would take a large share of `localStorage`'s quota. | `src/frontend/features/pi/useSessionWaves.ts:51` |
| [`MAX_STORED_SESSIONS`](#interface-MAX_STORED_SESSIONS) | constant | ×0 | ×0 | Answers stored at most: those of the sessions stored most recently. | `src/frontend/features/pi/useSessionWaves.ts:49` |
| [`TaskModels`](#interface-TaskModels) | type | ×0 | ×0 | The coder model of a task by task id, without its provider. | `src/frontend/features/pi/useSessionWaves.ts:17` |
| [`taskModels`](#interface-taskModels) | function | ×0 | ×0 | Each task's coder model (`provider/model` shown as `model`) from its coder's launch; a task without one is left out. | `src/frontend/features/pi/useSessionWaves.ts:20-27` |

<a id="interface-SessionFactory"></a>

**`SessionFactory`** · `src/frontend/features/pi/useSessionWaves.ts:30-42` · type · ×2 files · ×3 uses

```ts
export type SessionFactory
```

The factory's part of a session's panel.

<a id="interface-useSessionWaves"></a>

**`useSessionWaves`** · `src/frontend/features/pi/useSessionWaves.ts:110-159` · function · ×1 files · ×2 uses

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
