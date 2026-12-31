# `src/frontend/features/pi/session-page/sessionLog.ts`

Sorts a session's reports, decisions and landings into days, and builds the chip that answers a decision.

Consumes:
- The session log's entries and decisions and the factory's landings

Provides:
- Events newest first grouped by local day; reports without anything done and open decisions are left out
- The composer chip for a picked decision option, and finding the staged answer to a decision

Invariants:
- The answer line's prefix must match `ANSWER_ARROW` of the backend's `threads/session_log.py`, which settles the decision by it

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/features/conversation/composer/composerChips.ts`](../../conversation/composer/composerChips.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../../factory/panel/brainstormOverview.ts.md)
- [`src/frontend/features/threads/decisionAnswers.ts`](../../threads/decisionAnswers.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LandedWork`](#interface-LandedWork) | type | ×1 | ×1 |  | `src/frontend/features/pi/session-page/sessionLog.ts:8` |
| [`answerChip`](#interface-answerChip) | constant | ×1 | ×2 | The chip that answers `decision` with its option at `index`. | `src/frontend/features/pi/session-page/sessionLog.ts:28-31` |
| [`landedWork`](#interface-landedWork) | function | ×1 | ×1 | Newest first. | `src/frontend/features/pi/session-page/sessionLog.ts:22-25` |
| [`stagedAnswer`](#interface-stagedAnswer) | constant | ×1 | ×3 | The staged answer to `decision`, whatever its option. | `src/frontend/features/pi/session-page/sessionLog.ts:34-35` |
| [`workKey`](#interface-workKey) | constant | ×1 | ×1 | Two landings may share their second. | `src/frontend/features/pi/session-page/sessionLog.ts:11-12` |

<a id="interface-LandedWork"></a>

**`LandedWork`** · `src/frontend/features/pi/session-page/sessionLog.ts:8` · type · ×1 files · ×1 uses

```ts
export type LandedWork
```

<a id="interface-answerChip"></a>

**`answerChip`** · `src/frontend/features/pi/session-page/sessionLog.ts:28-31` · constant · ×1 files · ×2 uses

```ts
export const answerChip
```

The chip that answers `decision` with its option at `index`.

<a id="interface-landedWork"></a>

**`landedWork`** · `src/frontend/features/pi/session-page/sessionLog.ts:22-25` · function · ×1 files · ×1 uses

```ts
export function landedWork(landings: readonly SessionLanding[], plans: readonly PlanCard[]): LandedWork[]
```

Newest first.

<a id="interface-stagedAnswer"></a>

**`stagedAnswer`** · `src/frontend/features/pi/session-page/sessionLog.ts:34-35` · constant · ×1 files · ×3 uses

```ts
export const stagedAnswer
```

The staged answer to `decision`, whatever its option.

<a id="interface-workKey"></a>

**`workKey`** · `src/frontend/features/pi/session-page/sessionLog.ts:11-12` · constant · ×1 files · ×1 uses

```ts
export const workKey
```

Two landings may share their second.
