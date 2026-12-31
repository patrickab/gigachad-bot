# `src/frontend/features/threads/decisionAnswers.ts`

How a picked answer travels: as a line of the user's message, which the backend reads (`ANSWER_ARROW` in…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/OpenDecisions.tsx`](../pi/session-page/OpenDecisions.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](../pi/session-page/sessionLog.ts.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](DecisionCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`choiceIn`](#interface-choiceIn) | constant | ×2 | ×2 | The choice that a line of `text` answers `decision` with. | `src/frontend/features/threads/decisionAnswers.ts:26-27` |
| [`withoutAnswer`](#interface-withoutAnswer) | function | ×2 | ×2 | `draft` without its lines that answer `decision`; unchanged when it has none. | `src/frontend/features/threads/decisionAnswers.ts:30-34` |
| [`answerLine`](#interface-answerLine) | constant | ×1 | ×1 | The line that answers `decision` with `choice`. | `src/frontend/features/threads/decisionAnswers.ts:20` |
| [`choiceLabel`](#interface-choiceLabel) | constant | ×1 | ×1 | The short name of a choice: its option's code when it has one. | `src/frontend/features/threads/decisionAnswers.ts:17` |
| [`choicesOf`](#interface-choicesOf) | function | ×1 | ×1 | What can be picked: its options when they leave a choice, else what the kind its code names allows. That is nothing for… | `src/frontend/features/threads/decisionAnswers.ts:10-14` |
| [`isAnswerTo`](#interface-isAnswerTo) | constant | ×1 | ×1 | Whether `text` answers `decision`, whatever the choice. | `src/frontend/features/threads/decisionAnswers.ts:23` |
| [`withPicked`](#interface-withPicked) | function | ×1 | ×1 | `draft` with `decision` answered by `choice`, in place of another answer; without one when that choice stood there. | `src/frontend/features/threads/decisionAnswers.ts:37-41` |

<a id="interface-choiceIn"></a>

**`choiceIn`** · `src/frontend/features/threads/decisionAnswers.ts:26-27` · constant · ×2 files · ×2 uses

```ts
export const choiceIn
```

The choice that a line of `text` answers `decision` with.

<a id="interface-withoutAnswer"></a>

**`withoutAnswer`** · `src/frontend/features/threads/decisionAnswers.ts:30-34` · function · ×2 files · ×2 uses

```ts
export function withoutAnswer(draft: string, decision: SessionDecision): string
```

`draft` without its lines that answer `decision`; unchanged when it has none.

<a id="interface-answerLine"></a>

**`answerLine`** · `src/frontend/features/threads/decisionAnswers.ts:20` · constant · ×1 files · ×1 uses

```ts
export const answerLine
```

The line that answers `decision` with `choice`.

<a id="interface-choiceLabel"></a>

**`choiceLabel`** · `src/frontend/features/threads/decisionAnswers.ts:17` · constant · ×1 files · ×1 uses

```ts
export const choiceLabel
```

The short name of a choice: its option's code when it has one.

<a id="interface-choicesOf"></a>

**`choicesOf`** · `src/frontend/features/threads/decisionAnswers.ts:10-14` · function · ×1 files · ×1 uses

```ts
export function choicesOf({ code, options }: SessionDecision): string[]
```

What can be picked: its options when they leave a choice, else what the kind its code names allows.
That is nothing for an open question (`Q2`), which the user answers in their own words.

<a id="interface-isAnswerTo"></a>

**`isAnswerTo`** · `src/frontend/features/threads/decisionAnswers.ts:23` · constant · ×1 files · ×1 uses

```ts
export const isAnswerTo
```

Whether `text` answers `decision`, whatever the choice.

<a id="interface-withPicked"></a>

**`withPicked`** · `src/frontend/features/threads/decisionAnswers.ts:37-41` · function · ×1 files · ×1 uses

```ts
export function withPicked(draft: string, decision: SessionDecision, choice: string): string
```

`draft` with `decision` answered by `choice`, in place of another answer; without one when that choice stood there.
