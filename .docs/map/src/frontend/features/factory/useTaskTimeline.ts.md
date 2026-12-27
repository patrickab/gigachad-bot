# `src/frontend/features/factory/useTaskTimeline.ts`

Loads a factory task's history piece by piece as it grows, and groups it into rounds

The timeline is the factory's record of a task: messages, checks, reviews, states and the merge. It feeds the agent panel and the brief, and its growth tells the task screen to reload the diff.

Consumes:
- Factory command `tasks.timeline`, which answers entries after a cursor and the next cursor; each call starts a factory process
- Change notices of the task's agent session, which also covers the factory's own entries: they are written into that session's file

Provides:
- Entries in append order, and the same entries grouped by round with the summed review cost

Invariants:
- Two reads must never run at once, or they append the same entries twice; `useFactoryNotices` guarantees it, also across hiding and showing
- The task id is fixed at mount: an owner that changes it must remount

State:
- Entries and cursor live in the mounted hook, so every mount reads the timeline from its start

Facts:
- Messages, questions and the merge name no round and join the newest one, which works because a round is recorded before the coder turn it opens
- An empty session id still gives one read by the task id; its news are followed once the id is known, which causes one more read
- A finished task is not repeated on a timer; only a running one has the slow fallback

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/hooks/useFactoryNotices.ts`](../../hooks/useFactoryNotices.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskTimeline`](#interface-useTaskTimeline) | function | ×3 | ×3 | The timeline of task `taskId`, in append order. | `src/frontend/features/factory/useTaskTimeline.ts:91-112` |
| [`TimelineMessage`](#interface-TimelineMessage) | type | ×1 | ×1 | A message of the round's conversation: the user's or the coder's text, or the coder's question to the user. | `src/frontend/features/factory/useTaskTimeline.ts:14` |
| [`TimelineRound`](#interface-TimelineRound) | interface | ×1 | ×1 |  | `src/frontend/features/factory/useTaskTimeline.ts:16-25` |
| [`TimelineStep`](#interface-TimelineStep) | type | ×1 | ×1 | What ran in a round: a hook or gate, the review, the merge. | `src/frontend/features/factory/useTaskTimeline.ts:11` |
| [`groupTimeline`](#interface-groupTimeline) | function | ×1 | ×1 | Group timeline entries in append order by round. | `src/frontend/features/factory/useTaskTimeline.ts:40-79` |
| [`Timeline`](#interface-Timeline) | interface | ×0 | ×0 |  | `src/frontend/features/factory/useTaskTimeline.ts:27-31` |

<a id="interface-useTaskTimeline"></a>

**`useTaskTimeline`** · `src/frontend/features/factory/useTaskTimeline.ts:91-112` · function · ×3 files · ×3 uses

```ts
export function useTaskTimeline(taskId: string, sessionId: string, running: boolean): { entries: FactoryTimelineEntry[]; error: string }
```

The timeline of task `taskId`, in append order.

- Reads all of it once, then on from the last answer's `next` on each news of the task's session `sessionId`, and on
  the slow fallback while `running`; nothing while the page is hidden or the app tab is not in front, one read when it
  shows again
- `sessionId` is empty until it is known: the timeline is read once all the same, its news are followed from then on
- `taskId` is fixed per mount: key the owner by task
- A failed read keeps the entries and sets `error`, the next successful one clears it

<a id="interface-TimelineMessage"></a>

**`TimelineMessage`** · `src/frontend/features/factory/useTaskTimeline.ts:14` · type · ×1 files · ×1 uses

```ts
export type TimelineMessage
```

A message of the round's conversation: the user's or the coder's text, or the coder's question to the user.

<a id="interface-TimelineRound"></a>

**`TimelineRound`** · `src/frontend/features/factory/useTaskTimeline.ts:16-25` · interface · ×1 files · ×1 uses

```ts
export interface TimelineRound
```

<a id="interface-TimelineStep"></a>

**`TimelineStep`** · `src/frontend/features/factory/useTaskTimeline.ts:11` · type · ×1 files · ×1 uses

```ts
export type TimelineStep
```

What ran in a round: a hook or gate, the review, the merge.

<a id="interface-groupTimeline"></a>

**`groupTimeline`** · `src/frontend/features/factory/useTaskTimeline.ts:40-79` · function · ×1 files · ×1 uses

```ts
export function groupTimeline(entries: readonly FactoryTimelineEntry[]): Timeline
```

Group timeline entries in append order by round.

- Gates, reviews and states join the round they name, a merge, a started task, a message and a question (they name
  none) the newest round: the extension records a round before the coder turn it opens, and an answer continues it
- A round's `state` is the last one written for it: the approval and the merge of a round stay in its group

<a id="interface-Timeline"></a>

**`Timeline`** · `src/frontend/features/factory/useTaskTimeline.ts:27-31` · interface · ×0 files · ×0 uses

```ts
export interface Timeline
```
