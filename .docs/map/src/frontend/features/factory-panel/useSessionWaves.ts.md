# `src/frontend/features/factory-panel/useSessionWaves.ts`

What a factory session's top bar, panel and phone view show (a Pi session or an agent thread, by its id as the…

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../pi/useThreadWork.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFactory`](#interface-SessionFactory) | interface | ×2 | ×6 | The factory's part of a session's panel. | `src/frontend/features/factory-panel/useSessionWaves.ts:19-32` |
| [`useSessionWaves`](#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, as the factory selected and computed it. | `src/frontend/features/factory-panel/useSessionWaves.ts:107-123` |
| [`MAX_STORED_ANSWER_CHARS`](#interface-MAX_STORED_ANSWER_CHARS) | constant | ×0 | ×0 | A longer serialized answer is not stored: it would take a large share of `localStorage`'s quota. | `src/frontend/features/factory-panel/useSessionWaves.ts:41` |
| [`MAX_STORED_SESSIONS`](#interface-MAX_STORED_SESSIONS) | constant | ×0 | ×0 | Answers stored at most: those of the sessions stored most recently. | `src/frontend/features/factory-panel/useSessionWaves.ts:39` |

<a id="interface-SessionFactory"></a>

**`SessionFactory`** · `src/frontend/features/factory-panel/useSessionWaves.ts:19-32` · interface · ×2 files · ×6 uses

```ts
export interface SessionFactory
```

The factory's part of a session's panel.

<a id="interface-useSessionWaves"></a>

**`useSessionWaves`** · `src/frontend/features/factory-panel/useSessionWaves.ts:107-123` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`, as the factory selected and computed it.

- A null `sessionId` reads nothing (`isRead` false), e.g. a thread without an original Pi session
- Kept current while the app tab is in front and the page is visible, also with the panel closed: the top bar shows it too
- Until the first read answers, the answer this browser last stored for the session (`localStorage`)
- A failed read, or one the parser rejects, keeps the last answer and is reported in `error`

<a id="interface-MAX_STORED_ANSWER_CHARS"></a>

**`MAX_STORED_ANSWER_CHARS`** · `src/frontend/features/factory-panel/useSessionWaves.ts:41` · constant · ×0 files · ×0 uses

```ts
export const MAX_STORED_ANSWER_CHARS
```

A longer serialized answer is not stored: it would take a large share of `localStorage`'s quota.

<a id="interface-MAX_STORED_SESSIONS"></a>

**`MAX_STORED_SESSIONS`** · `src/frontend/features/factory-panel/useSessionWaves.ts:39` · constant · ×0 files · ×0 uses

```ts
export const MAX_STORED_SESSIONS
```

Answers stored at most: those of the sessions stored most recently.
