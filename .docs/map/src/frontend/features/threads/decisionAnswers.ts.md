# `src/frontend/features/threads/decisionAnswers.ts`

How a picked option travels: as a line of the user's message, which the backend reads (`ANSWER_ARROW` in…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../pi/session-page/SessionOverview.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](../pi/session-page/sessionLog.ts.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](DecisionCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`answerLine`](#interface-answerLine) | constant | ×2 | ×2 | The line that answers `decision` with its option at `index`. | `src/frontend/features/threads/decisionAnswers.ts:9` |
| [`optionCode`](#interface-optionCode) | constant | ×2 | ×2 |  | `src/frontend/features/threads/decisionAnswers.ts:6` |
| [`withoutAnswer`](#interface-withoutAnswer) | function | ×2 | ×2 | `draft` without its lines that answer `decision`; unchanged when it has none. | `src/frontend/features/threads/decisionAnswers.ts:15-19` |
| [`isAnswerTo`](#interface-isAnswerTo) | constant | ×1 | ×1 | Whether `text` answers `decision`, whatever its option. | `src/frontend/features/threads/decisionAnswers.ts:12` |
| [`withPickedOption`](#interface-withPickedOption) | function | ×1 | ×1 | `draft` with `decision` answered by the option at `index`, in place of another answer; without one when that option… | `src/frontend/features/threads/decisionAnswers.ts:22-26` |

<a id="interface-answerLine"></a>

**`answerLine`** · `src/frontend/features/threads/decisionAnswers.ts:9` · constant · ×2 files · ×2 uses

```ts
export const answerLine
```

The line that answers `decision` with its option at `index`.

<a id="interface-optionCode"></a>

**`optionCode`** · `src/frontend/features/threads/decisionAnswers.ts:6` · constant · ×2 files · ×2 uses

```ts
export const optionCode
```

<a id="interface-withoutAnswer"></a>

**`withoutAnswer`** · `src/frontend/features/threads/decisionAnswers.ts:15-19` · function · ×2 files · ×2 uses

```ts
export function withoutAnswer(draft: string, decision: SessionDecision): string
```

`draft` without its lines that answer `decision`; unchanged when it has none.

<a id="interface-isAnswerTo"></a>

**`isAnswerTo`** · `src/frontend/features/threads/decisionAnswers.ts:12` · constant · ×1 files · ×1 uses

```ts
export const isAnswerTo
```

Whether `text` answers `decision`, whatever its option.

<a id="interface-withPickedOption"></a>

**`withPickedOption`** · `src/frontend/features/threads/decisionAnswers.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function withPickedOption(draft: string, decision: SessionDecision, index: number): string
```

`draft` with `decision` answered by the option at `index`, in place of another answer; without one when that option stood there.
