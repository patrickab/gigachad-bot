# `packages/agent-factory/src/wave/wave-questions.ts`

Tells which questions of a wave's orchestrator and of its coders are open, and which messages wake the orchestrator

An orchestrator, the agent that plans a wave's tasks, may ask its supervisor. That question and that it was answered or returned are recorded here in the wave's log, so that the runner knows whether the wave rests; the texts of answers stay in the message pools. The questions its coders ask it live in the pools alone; here the wave's runner learns which of them a turn left open.

Consumes:
- The wave's log and its lock, through the wave store
- The rule which kinds of pool messages wake an orchestrator (`agents/messages.ts`)
- Whether a runner of a release without message pools drives the wave (`base/release-roots.ts`)
- The sessions of tasks waiting for an answer, which name the pool message each coder waits on
- The message pools, through their client: which coders' questions are still open

Provides:
- Whether an own question is open, and whether it makes the wave rest
- Recording of questions and answers, once per id, with the measured wait and a poke of the wave
- The ids of the pool messages settled turns were given
- The coders' questions a turn was given and left open, for the note to the supervisor
- The one-time posting of a coder's question asked before the pools, under an id derived from its task and the time it began to wait

Invariants:
- A question with an id is closed only by an `answered` event with that id, wherever in the log it stands
- Only an open question without a default rests the wave
- No `answered` event is written while such an older runner lives: it cannot fold that kind and would die; the `message` event of the handover closes a question without an id there

Facts:
- An answer to a question without an id looks like a plain message in the pool: its `answered` event is what wakes the orchestrator
- Such answers are counted against the counts in `told` events: a `told` after the answer may be of a turn that began before it came and never read it
- A returned message names only the original's id: from another pool than the orchestrator's own it counts as a returned question
- Whether the orchestrator asked since a coder's question is judged from the earlier of two times: a pool message is stored before its task rests, one asked before the pools is stored later

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](coder-seat.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/stats/insights-standstills.ts`](../stats/insights-standstills.ts.md)
- [`packages/agent-factory/src/wave/older-messages.ts`](older-messages.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openOrchestratorQuestion`](#interface-openOrchestratorQuestion) | function | ×4 | ×4 | The newest open own question; null: none. | `packages/agent-factory/src/wave/wave-questions.ts:56-61` |
| [`awaitsOrchestratorAnswer`](#interface-awaitsOrchestratorAnswer) | function | ×2 | ×3 | Whether an orchestrating wave given no task (the factory's conflict tasks do not count) waits on its orchestrator's… | `packages/agent-factory/src/wave/wave-questions.ts:101-103` |
| [`isOrchestratorQuestionOpenAt`](#interface-isOrchestratorQuestionOpenAt) | function | ×2 | ×2 | Whether the own question at `index` of `events` is open. | `packages/agent-factory/src/wave/wave-questions.ts:42-46` |
| [`recordOrchestratorAnswer`](#interface-recordOrchestratorAnswer) | function | ×2 | ×4 | Answered or returned. null: the open question without an id. | `packages/agent-factory/src/wave/wave-questions.ts:121-137` |
| [`untoldAnswerCount`](#interface-untoldAnswerCount) | function | ×2 | ×2 | How many answers to own questions without an id no settled turn was given. Counted, not judged by a later `told`: that… | `packages/agent-factory/src/wave/wave-questions.ts:82-86` |
| [`CoderQuestion`](#interface-CoderQuestion) | interface | ×1 | ×3 | What the coder of a task at rest waits on. `askedAt`: when its task began to wait. | `packages/agent-factory/src/wave/wave-questions.ts:145-154` |
| [`awaitedCoderQuestions`](#interface-awaitedCoderQuestions) | function | ×1 | ×1 | The questions the wave's coders wait on, their runners gone; `views`: its started tasks by key. | `packages/agent-factory/src/wave/wave-questions.ts:157-173` |
| [`hasRestingQuestion`](#interface-hasRestingQuestion) | function | ×1 | ×1 | Whether an open own question has no default: nothing goes on until it is answered. | `packages/agent-factory/src/wave/wave-questions.ts:69-71` |
| [`openOrchestratorQuestionIndex`](#interface-openOrchestratorQuestionIndex) | function | ×1 | ×1 | The index of the newest open own question; -1 when none. | `packages/agent-factory/src/wave/wave-questions.ts:51-53` |
| [`openQuestionWithoutId`](#interface-openQuestionWithoutId) | function | ×1 | ×2 | The newest open own question without an id. | `packages/agent-factory/src/wave/wave-questions.ts:64-66` |
| [`postOlderQuestions`](#interface-postOlderQuestions) | function | ×1 | ×1 | Posts those of `questions` asked before the pools to the orchestrator, until a turn was given them; `events`: the… | `packages/agent-factory/src/wave/wave-questions.ts:176-183` |
| [`questionsLeftOpen`](#interface-questionsLeftOpen) | function | ×1 | ×1 | Those of `questions` a turn was given and left to nobody: still open, not noted to the supervisor, and no question the… | `packages/agent-factory/src/wave/wave-questions.ts:189-202` |
| [`recordAnswerWait`](#interface-recordAnswerWait) | function | ×1 | ×1 | The orchestrator's wait, from its question at `startedAt` until now, as a span of its run facts. | `packages/agent-factory/src/wave/wave-questions.ts:140-142` |
| [`recordOrchestratorQuestion`](#interface-recordOrchestratorQuestion) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-questions.ts:105-113` |
| [`toldMessageIds`](#interface-toldMessageIds) | function | ×1 | ×1 | Ids of the pool messages a settled turn was given. | `packages/agent-factory/src/wave/wave-questions.ts:205-207` |
| [`wakesOrchestrator`](#interface-wakesOrchestrator) | function | ×1 | ×1 | Whether the pool message `message` to the orchestrator starts a turn. What came back undelivered names only its id: the… | `packages/agent-factory/src/wave/wave-questions.ts:92-95` |
| [`OrchestratorQuestion`](#interface-OrchestratorQuestion) | type | ×0 | ×0 | `id`: of its pool message, null for one without. `default`: what the orchestrator takes unanswered, null: it waits. | `packages/agent-factory/src/wave/wave-questions.ts:33` |

<a id="interface-openOrchestratorQuestion"></a>

**`openOrchestratorQuestion`** · `packages/agent-factory/src/wave/wave-questions.ts:56-61` · function · ×4 files · ×4 uses

```ts
export function openOrchestratorQuestion(events: readonly WaveEvent[]): OrchestratorQuestion | null
```

The newest open own question; null: none.

<a id="interface-awaitsOrchestratorAnswer"></a>

**`awaitsOrchestratorAnswer`** · `packages/agent-factory/src/wave/wave-questions.ts:101-103` · function · ×2 files · ×3 uses

```ts
export function awaitsOrchestratorAnswer(fold: Pick<WaveFold, "stage" | "tasks" | "fixes" | "conflicts" | "minorsTasks">, events: readonly WaveEvent[]): boolean
```

Whether an orchestrating wave given no task (the factory's conflict tasks do not count) waits on its orchestrator's
question: its runner takes no orchestrating turn and rests, and the wave is not interrupted.

<a id="interface-isOrchestratorQuestionOpenAt"></a>

**`isOrchestratorQuestionOpenAt`** · `packages/agent-factory/src/wave/wave-questions.ts:42-46` · function · ×2 files · ×2 uses

```ts
export function isOrchestratorQuestionOpenAt(events: readonly WaveEvent[], index: number): boolean
```

Whether the own question at `index` of `events` is open.

<a id="interface-recordOrchestratorAnswer"></a>

**`recordOrchestratorAnswer`** · `packages/agent-factory/src/wave/wave-questions.ts:121-137` · function · ×2 files · ×4 uses

```ts
export async function recordOrchestratorAnswer(wave: string, question: string | null): Promise<void>
```

Answered or returned. null: the open question without an id.
- Records nothing while a runner of an older release drives the wave
- Records the orchestrator's `answer_wait` span (contract run-facts) from the question's event on
- Pokes a building or orchestrating wave so that its orchestrator's turn comes at once

<a id="interface-untoldAnswerCount"></a>

**`untoldAnswerCount`** · `packages/agent-factory/src/wave/wave-questions.ts:82-86` · function · ×2 files · ×2 uses

```ts
export function untoldAnswerCount(events: readonly WaveEvent[]): number
```

How many answers to own questions without an id no settled turn was given. Counted, not judged by a later `told`: that
may be of a turn that began before the answer came.

<a id="interface-CoderQuestion"></a>

**`CoderQuestion`** · `packages/agent-factory/src/wave/wave-questions.ts:145-154` · interface · ×1 files · ×3 uses

```ts
export interface CoderQuestion
```

What the coder of a task at rest waits on. `askedAt`: when its task began to wait.

<a id="interface-awaitedCoderQuestions"></a>

**`awaitedCoderQuestions`** · `packages/agent-factory/src/wave/wave-questions.ts:157-173` · function · ×1 files · ×1 uses

```ts
export async function awaitedCoderQuestions(views: ReadonlyMap<string, TaskView>): Promise<CoderQuestion[]>
```

The questions the wave's coders wait on, their runners gone; `views`: its started tasks by key.

<a id="interface-hasRestingQuestion"></a>

**`hasRestingQuestion`** · `packages/agent-factory/src/wave/wave-questions.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function hasRestingQuestion(events: readonly WaveEvent[]): boolean
```

Whether an open own question has no default: nothing goes on until it is answered.

<a id="interface-openOrchestratorQuestionIndex"></a>

**`openOrchestratorQuestionIndex`** · `packages/agent-factory/src/wave/wave-questions.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function openOrchestratorQuestionIndex(events: readonly WaveEvent[]): number
```

The index of the newest open own question; -1 when none.

<a id="interface-openQuestionWithoutId"></a>

**`openQuestionWithoutId`** · `packages/agent-factory/src/wave/wave-questions.ts:64-66` · function · ×1 files · ×2 uses

```ts
export function openQuestionWithoutId(events: readonly WaveEvent[]): QuestionNote | undefined
```

The newest open own question without an id.

<a id="interface-postOlderQuestions"></a>

**`postOlderQuestions`** · `packages/agent-factory/src/wave/wave-questions.ts:176-183` · function · ×1 files · ×1 uses

```ts
export async function postOlderQuestions(fold: WaveFold, questions: readonly CoderQuestion[], events: readonly WaveEvent[]): Promise<void>
```

Posts those of `questions` asked before the pools to the orchestrator, until a turn was given them; `events`: the wave's log.

<a id="interface-questionsLeftOpen"></a>

**`questionsLeftOpen`** · `packages/agent-factory/src/wave/wave-questions.ts:189-202` · function · ×1 files · ×1 uses

```ts
export async function questionsLeftOpen(wave: string, questions: readonly CoderQuestion[], events: readonly WaveEvent[]): Promise<CoderQuestion[]>
```

Those of `questions` a turn was given and left to nobody: still open, not noted to the supervisor, and no question
the orchestrator asked since is open. `events`: the wave's log.

<a id="interface-recordAnswerWait"></a>

**`recordAnswerWait`** · `packages/agent-factory/src/wave/wave-questions.ts:140-142` · function · ×1 files · ×1 uses

```ts
export async function recordAnswerWait(wave: string, startedAt: string): Promise<void>
```

The orchestrator's wait, from its question at `startedAt` until now, as a span of its run facts.

<a id="interface-recordOrchestratorQuestion"></a>

**`recordOrchestratorQuestion`** · `packages/agent-factory/src/wave/wave-questions.ts:105-113` · function · ×1 files · ×1 uses

```ts
export async function recordOrchestratorQuestion(wave: string, question: OrchestratorQuestion & { id: string }): Promise<void>
```

<a id="interface-toldMessageIds"></a>

**`toldMessageIds`** · `packages/agent-factory/src/wave/wave-questions.ts:205-207` · function · ×1 files · ×1 uses

```ts
export function toldMessageIds(events: readonly WaveEvent[]): Set<string>
```

Ids of the pool messages a settled turn was given.

<a id="interface-wakesOrchestrator"></a>

**`wakesOrchestrator`** · `packages/agent-factory/src/wave/wave-questions.ts:92-95` · function · ×1 files · ×1 uses

```ts
export function wakesOrchestrator(message: PoolMessage, events: readonly WaveEvent[]): boolean
```

Whether the pool message `message` to the orchestrator starts a turn. What came back undelivered names only its id: the
log knows the questions of the orchestrator's own pool, one of another pool counts as a question.

<a id="interface-OrchestratorQuestion"></a>

**`OrchestratorQuestion`** · `packages/agent-factory/src/wave/wave-questions.ts:33` · type · ×0 files · ×0 uses

```ts
export type OrchestratorQuestion
```

`id`: of its pool message, null for one without. `default`: what the orchestrator takes unanswered, null: it waits.
