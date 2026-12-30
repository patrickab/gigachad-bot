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

- [`src/frontend/features/pi/session-page/BriefingPanel.tsx`](BriefingPanel.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LogEvent`](#interface-LogEvent) | type | ×1 | ×1 |  | `src/frontend/features/pi/session-page/sessionLog.ts:8-13` |
| [`answerChip`](#interface-answerChip) | constant | ×1 | ×2 | The chip that answers `decision` with its option at `index`. | `src/frontend/features/pi/session-page/sessionLog.ts:42-45` |
| [`logDays`](#interface-logDays) | function | ×1 | ×1 | Newest first, by local day; left out are reports without anything done and open decisions. | `src/frontend/features/pi/session-page/sessionLog.ts:30-39` |
| [`stagedAnswer`](#interface-stagedAnswer) | constant | ×1 | ×1 | The staged answer to `decision`, whatever its option. | `src/frontend/features/pi/session-page/sessionLog.ts:48-49` |
| [`LogDay`](#interface-LogDay) | interface | ×0 | ×0 |  | `src/frontend/features/pi/session-page/sessionLog.ts:15-18` |

<a id="interface-LogEvent"></a>

**`LogEvent`** · `src/frontend/features/pi/session-page/sessionLog.ts:8-13` · type · ×1 files · ×1 uses

```ts
export type LogEvent
```

<a id="interface-answerChip"></a>

**`answerChip`** · `src/frontend/features/pi/session-page/sessionLog.ts:42-45` · constant · ×1 files · ×2 uses

```ts
export const answerChip
```

The chip that answers `decision` with its option at `index`.

<a id="interface-logDays"></a>

**`logDays`** · `src/frontend/features/pi/session-page/sessionLog.ts:30-39` · function · ×1 files · ×1 uses

```ts
export function logDays(reports: readonly SessionLogEntry[], decisions: readonly SessionDecision[], landings: readonly SessionLanding[], plans: readonly PlanCard[] = []): LogDay[]
```

Newest first, by local day; left out are reports without anything done and open decisions.

<a id="interface-stagedAnswer"></a>

**`stagedAnswer`** · `src/frontend/features/pi/session-page/sessionLog.ts:48-49` · constant · ×1 files · ×1 uses

```ts
export const stagedAnswer
```

The staged answer to `decision`, whatever its option.

<a id="interface-LogDay"></a>

**`LogDay`** · `src/frontend/features/pi/session-page/sessionLog.ts:15-18` · interface · ×0 files · ×0 uses

```ts
export interface LogDay
```
