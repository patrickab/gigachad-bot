# `src/frontend/features/factory/useTaskTimeline.ts`

A task's timeline. Consumes the core's `tasks.timeline` (the task's session as entries, read on from a cursor),…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/factory/useTaskSession.ts`](useTaskSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskTimeline`](#interface-useTaskTimeline) | function | ×2 | ×2 | The timeline of task `taskId`, in append order. | `src/frontend/features/factory/useTaskTimeline.ts:126-142` |
| [`TIMELINE_POLL_MS`](#interface-TIMELINE_POLL_MS) | constant | ×1 | ×1 | How often the timeline of a task a runner holds is read on: the coder's messages land in its session file. | `src/frontend/features/factory/useTaskTimeline.ts:11` |
| [`TimelineMessage`](#interface-TimelineMessage) | type | ×1 | ×1 | A message of the round's conversation: the user's or the coder's text, or the coder's question to the user. | `src/frontend/features/factory/useTaskTimeline.ts:17` |
| [`TimelineRound`](#interface-TimelineRound) | interface | ×1 | ×1 |  | `src/frontend/features/factory/useTaskTimeline.ts:19-28` |
| [`TimelineStep`](#interface-TimelineStep) | type | ×1 | ×1 | What ran in a round: a hook or gate, the review, the merge. | `src/frontend/features/factory/useTaskTimeline.ts:14` |
| [`groupTimeline`](#interface-groupTimeline) | function | ×1 | ×1 | Group timeline entries in append order by round. | `src/frontend/features/factory/useTaskTimeline.ts:43-82` |
| [`Timeline`](#interface-Timeline) | interface | ×0 | ×0 |  | `src/frontend/features/factory/useTaskTimeline.ts:30-34` |

<a id="interface-useTaskTimeline"></a>

**`useTaskTimeline`** · `src/frontend/features/factory/useTaskTimeline.ts:126-142` · function · ×2 files · ×2 uses

```ts
export function useTaskTimeline(taskId: string, revision: string, running: boolean): { entries: FactoryTimelineEntry[]; error: string }
```

The timeline of task `taskId`, in append order.

- Reads all of it once, then on from the last answer's `next` whenever `revision` changes (the owner passes a value
  that moves with the task) and every `TIMELINE_POLL_MS` while `running` and no read is pending
  (paused while the page is hidden or the app tab is not in front, one read when either returns)
- Reads run one after another, so no entry arrives twice
- `taskId` is fixed per mount: key the owner by task
- A failed read keeps the entries and sets `error`, the next successful one clears it

<a id="interface-TIMELINE_POLL_MS"></a>

**`TIMELINE_POLL_MS`** · `src/frontend/features/factory/useTaskTimeline.ts:11` · constant · ×1 files · ×1 uses

```ts
export const TIMELINE_POLL_MS
```

How often the timeline of a task a runner holds is read on: the coder's messages land in its session file.

<a id="interface-TimelineMessage"></a>

**`TimelineMessage`** · `src/frontend/features/factory/useTaskTimeline.ts:17` · type · ×1 files · ×1 uses

```ts
export type TimelineMessage
```

A message of the round's conversation: the user's or the coder's text, or the coder's question to the user.

<a id="interface-TimelineRound"></a>

**`TimelineRound`** · `src/frontend/features/factory/useTaskTimeline.ts:19-28` · interface · ×1 files · ×1 uses

```ts
export interface TimelineRound
```

<a id="interface-TimelineStep"></a>

**`TimelineStep`** · `src/frontend/features/factory/useTaskTimeline.ts:14` · type · ×1 files · ×1 uses

```ts
export type TimelineStep
```

What ran in a round: a hook or gate, the review, the merge.

<a id="interface-groupTimeline"></a>

**`groupTimeline`** · `src/frontend/features/factory/useTaskTimeline.ts:43-82` · function · ×1 files · ×1 uses

```ts
export function groupTimeline(entries: readonly FactoryTimelineEntry[]): Timeline
```

Group timeline entries in append order by round.

- Gates, reviews and states join the round they name, a merge, a started task, a message and a question (they name
  none) the newest round: the extension records a round before the coder turn it opens, and an answer continues it
- A round's `state` is the last one written for it: the approval and the merge of a round stay in its group

<a id="interface-Timeline"></a>

**`Timeline`** · `src/frontend/features/factory/useTaskTimeline.ts:30-34` · interface · ×0 files · ×0 uses

```ts
export interface Timeline
```
