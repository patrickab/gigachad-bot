# `src/frontend/features/pi/btw.ts`

Rules of `/btw` side questions: recognises the command and rebuilds questions and answers from a hidden forked thread

A side question is asked beside a running agent thread without disturbing it: it goes to a hidden fork of the thread. This file parses the command, marks what is sent to the fork, and reads the fork's transcript back as the exchanges the side-question panel shows.

Consumes:
- The fork's thread summary and transcript, including its streaming answer

Provides:
- The check that a text is a `/btw` command, which is sent at once even while a run is active
- The question's text with the prefix that keeps the fork from changing files
- The fork as question, answer, follow-ups and status

Invariants:
- Only user items starting with the side-question prefix count as questions, so history inherited from the parent thread never does
- Changing the prefix makes the exchanges of existing forks unreadable, because it is matched in their transcripts

Facts:
- Only the newest exchange carries the running or failed status of a follow-up; earlier follow-ups read as done
- The just-asked question stands in until the transcript holds an exchange
- The first question's status is the fork's current status, also while a follow-up runs

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/BtwPanel.tsx`](BtwPanel.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](useThreadSideQuestion.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BtwThread`](#interface-BtwThread) | interface | ×2 | ×5 |  | `src/frontend/features/pi/btw.ts:14-22` |
| [`isBtwCommand`](#interface-isBtwCommand) | function | ×1 | ×1 |  | `src/frontend/features/pi/btw.ts:27-29` |
| [`parseSideQuestion`](#interface-parseSideQuestion) | function | ×1 | ×1 | The question of a `/btw &lt;question>` command; null for any other text, also the extension's `/btw-*` commands. | `src/frontend/features/pi/btw.ts:37-39` |
| [`sideQuestionText`](#interface-sideQuestionText) | function | ×1 | ×1 |  | `src/frontend/features/pi/btw.ts:41-43` |
| [`sideQuestionThread`](#interface-sideQuestionThread) | function | ×1 | ×1 | A side-question fork as the panel shows it; null while it has nothing to show. | `src/frontend/features/pi/btw.ts:70-93` |
| [`BtwFollowUp`](#interface-BtwFollowUp) | interface | ×0 | ×0 |  | `src/frontend/features/pi/btw.ts:12` |
| [`BtwStatus`](#interface-BtwStatus) | type | ×0 | ×0 |  | `src/frontend/features/pi/btw.ts:10` |
| [`SIDE_QUESTION_PREFIX`](#interface-SIDE_QUESTION_PREFIX) | constant | ×0 | ×0 | Opens every side question and follow-up sent to a fork: marks it as one and keeps the fork from acting. | `src/frontend/features/pi/btw.ts:32` |

<a id="interface-BtwThread"></a>

**`BtwThread`** · `src/frontend/features/pi/btw.ts:14-22` · interface · ×2 files · ×5 uses

```ts
export interface BtwThread
```

<a id="interface-isBtwCommand"></a>

**`isBtwCommand`** · `src/frontend/features/pi/btw.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function isBtwCommand(text: string): boolean
```

<a id="interface-parseSideQuestion"></a>

**`parseSideQuestion`** · `src/frontend/features/pi/btw.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function parseSideQuestion(text: string): string | null
```

The question of a `/btw <question>` command; null for any other text, also the extension's `/btw-*` commands.

<a id="interface-sideQuestionText"></a>

**`sideQuestionText`** · `src/frontend/features/pi/btw.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function sideQuestionText(question: string): string
```

<a id="interface-sideQuestionThread"></a>

**`sideQuestionThread`** · `src/frontend/features/pi/btw.ts:70-93` · function · ×1 files · ×1 uses

```ts
export function sideQuestionThread(
  fork: ThreadSummary, transcript: Transcript | undefined, askedQuestion: string | undefined, failure: string | undefined,
): BtwThread | null
```

A side-question fork as the panel shows it; null while it has nothing to show.

- `askedQuestion` stands in while the transcript holds no exchange yet (just asked, not read yet)
- `failure` (the ask or a follow-up was refused) marks the newest exchange as failed

<a id="interface-BtwFollowUp"></a>

**`BtwFollowUp`** · `src/frontend/features/pi/btw.ts:12` · interface · ×0 files · ×0 uses

```ts
export interface BtwFollowUp
```

<a id="interface-BtwStatus"></a>

**`BtwStatus`** · `src/frontend/features/pi/btw.ts:10` · type · ×0 files · ×0 uses

```ts
export type BtwStatus
```

<a id="interface-SIDE_QUESTION_PREFIX"></a>

**`SIDE_QUESTION_PREFIX`** · `src/frontend/features/pi/btw.ts:32` · constant · ×0 files · ×0 uses

```ts
export const SIDE_QUESTION_PREFIX
```

Opens every side question and follow-up sent to a fork: marks it as one and keeps the fork from acting.
