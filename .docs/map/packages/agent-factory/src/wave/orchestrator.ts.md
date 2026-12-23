# `packages/agent-factory/src/wave/orchestrator.ts`

Runs a wave's orchestrator turns (orchestrating, coder-question answer, ruling, relay) in one resumed Pi session.

All turn kinds share one session and one turn lock, so a wave's turns run strictly one after another. On a coder's question (`answerQuestion`) the orchestrator answers with its own `tasks.message` or passes the question on with `ask_supervisor`; the factory reads no answer from the turn.

Consumes:
- wave log (untold messages, contract changes, handoffs, syncs)
- role-child launch, pi-slots, wave-store
- context-map's goalMap and goalNamesMapDirectory, read at the wave's base
- the repo's settings for the orchestrator role tier and the tier models

Provides:
- runOrchestrator, answerQuestion, ruleOn, relayChanges
- orchestratorHome and the ORCHESTRATOR_*_ENV constants

Invariants:
- orchestratorTurn takes `turn.lock` with an infinite wait: a question turn queues behind any running orchestrating, ruling or relay turn
- answerQuestion returns only whether the turn ran (false: cut short); nothing turns reply text or a handoff field into an answer (contract answer-turn)
- On the engine an answer turn sends ANSWER_HANDOFF: an ending with one `done` field that is no closing and that nothing reads
- Every turn kind picks its tier the same way (orchestratorAgent): the repo's orchestrator role tier when the goal names a file or directory of the map, else huge (also when the map cannot be read), so a session keeps its model while its goal stays
- The orchestrator_launch event records the tier and model the turn runs on

Facts:
- The answer prompt names the task's key, says reply text reaches nobody, and allows orchestration_done only when the turn also changed the plan

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/waves-list-sample.ts`](../../scripts/waves-list-sample.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](../pi/agent-values.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](../pi/reviewer-tool.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ORCHESTRATOR_WAVE_ENV`](#interface-ORCHESTRATOR_WAVE_ENV) | constant | ×3 | ×4 |  | `packages/agent-factory/src/wave/orchestrator.ts:73` |
| [`orchestratorHome`](#interface-orchestratorHome) | function | ×3 | ×3 | The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's… | `packages/agent-factory/src/wave/orchestrator.ts:80-82` |
| [`ORCHESTRATOR_PLAN_ENV`](#interface-ORCHESTRATOR_PLAN_ENV) | constant | ×2 | ×3 |  | `packages/agent-factory/src/wave/orchestrator.ts:72` |
| [`ORCHESTRATOR_QUESTION_TASK_ENV`](#interface-ORCHESTRATOR_QUESTION_TASK_ENV) | constant | ×2 | ×2 | The task whose coder's question the orchestrator's turn answers: its `ask_supervisor` passes that question on. | `packages/agent-factory/src/wave/orchestrator.ts:75` |
| [`ORCHESTRATOR_WORKTREE_ENV`](#interface-ORCHESTRATOR_WORKTREE_ENV) | constant | ×2 | ×2 |  | `packages/agent-factory/src/wave/orchestrator.ts:76` |
| [`OrchestrationClosing`](#interface-OrchestrationClosing) | type | ×2 | ×3 | The orchestrator's closing of a wave, restated in full by every `orchestration_done`. | `packages/agent-factory/src/wave/orchestrator.ts:85-93` |
| [`RecordClosing`](#interface-RecordClosing) | type | ×2 | ×6 | `orchestration_done`'s effect on a thread's closing handoff: checks it, stores its decisions in the wave's contract,… | `packages/agent-factory/src/wave/orchestrator.ts:96` |
| [`ORCHESTRATION_DONE_TOOL`](#interface-ORCHESTRATION_DONE_TOOL) | constant | ×1 | ×6 |  | `packages/agent-factory/src/wave/orchestrator.ts:71` |
| [`ORCHESTRATOR_TURN_LOCK`](#interface-ORCHESTRATOR_TURN_LOCK) | constant | ×1 | ×1 | In the orchestrator's directory: held while a turn runs, so views know one does. | `packages/agent-factory/src/wave/orchestrator.ts:78` |
| [`OrchestratingSituation`](#interface-OrchestratingSituation) | type | ×1 | ×1 | What the runner knows for an orchestrating turn: `before` the goal its last finished turn was given (null before one),… | `packages/agent-factory/src/wave/orchestrator.ts:121-125` |
| [`TurnDeps`](#interface-TurnDeps) | type | ×1 | ×5 |  | `packages/agent-factory/src/wave/orchestrator.ts:314` |
| [`UntoldItems`](#interface-UntoldItems) | interface | ×1 | ×1 |  | `packages/agent-factory/src/wave/orchestrator.ts:282-288` |
| [`answerQuestion`](#interface-answerQuestion) | function | ×1 | ×1 | The orchestrator's turn on the question of `task`'s coder in the wave `fold`; it answers with its own `tasks.message`… | `packages/agent-factory/src/wave/orchestrator.ts:429-441` |
| [`relayChanges`](#interface-relayChanges) | function | ×1 | ×1 | The orchestrator's turn on the messages, contract changes, coders' handoffs and branch syncs its building wave was not… | `packages/agent-factory/src/wave/orchestrator.ts:473-488` |
| [`ruleOn`](#interface-ruleOn) | function | ×1 | ×1 | The orchestrator's ruling turn on the block of `task` (null: the wave's rejection or failed suites, by `fold.reason`),… | `packages/agent-factory/src/wave/orchestrator.ts:447-465` |
| [`runOrchestrator`](#interface-runOrchestrator) | function | ×1 | ×1 | One orchestrating turn of the wave's orchestrator for the wave `fold`; `planDocument`: `plans.get`'s text, null for a… | `packages/agent-factory/src/wave/orchestrator.ts:409-423` |
| [`untoldItems`](#interface-untoldItems) | function | ×1 | ×1 | What the wave's orchestrator was not told yet: what its next turn is given, and what a building wave's relay is for. | `packages/agent-factory/src/wave/orchestrator.ts:291-298` |
| [`OrchestratorRun`](#interface-OrchestratorRun) | type | ×0 | ×0 | What an orchestrating turn produced: the last `orchestration_done` closing (null: it ended without one) and whether it… | `packages/agent-factory/src/wave/orchestrator.ts:99` |
| [`freeSlotLine`](#interface-freeSlotLine) | function | ×0 | ×0 | The free pi-slots now; the caller's own turn holds one of them. | `packages/agent-factory/src/wave/orchestrator.ts:176-180` |
| [`orchestrationClosing`](#interface-orchestrationClosing) | function | ×0 | ×0 | The last successful `orchestration_done` closing in the orchestrator's events, null when it never called it. | `packages/agent-factory/src/wave/orchestrator.ts:105-115` |
| [`scoutsSection`](#interface-scoutsSection) | function | ×0 | ×0 | The scouts' section: every scout of the plan's store with its state, starter, concern, questions, writes and report. | `packages/agent-factory/src/wave/orchestrator.ts:199-211` |
| [`untoldTaskHandoffs`](#interface-untoldTaskHandoffs) | function | ×0 | ×0 | The handoffs of the wave's started tasks no turn of its orchestrator was told yet (contract coder-handoffs); `events`… | `packages/agent-factory/src/wave/orchestrator.ts:264-280` |

<a id="interface-ORCHESTRATOR_WAVE_ENV"></a>

**`ORCHESTRATOR_WAVE_ENV`** · `packages/agent-factory/src/wave/orchestrator.ts:73` · constant · ×3 files · ×4 uses

```ts
export const ORCHESTRATOR_WAVE_ENV
```

<a id="interface-orchestratorHome"></a>

**`orchestratorHome`** · `packages/agent-factory/src/wave/orchestrator.ts:80-82` · function · ×3 files · ×3 uses

```ts
export function orchestratorHome(waveId: string): { dir: string; sessionId: string }
```

The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's reviews; the id holds the wave, so `findSession` finds this wave's session.

<a id="interface-ORCHESTRATOR_PLAN_ENV"></a>

**`ORCHESTRATOR_PLAN_ENV`** · `packages/agent-factory/src/wave/orchestrator.ts:72` · constant · ×2 files · ×3 uses

```ts
export const ORCHESTRATOR_PLAN_ENV
```

<a id="interface-ORCHESTRATOR_QUESTION_TASK_ENV"></a>

**`ORCHESTRATOR_QUESTION_TASK_ENV`** · `packages/agent-factory/src/wave/orchestrator.ts:75` · constant · ×2 files · ×2 uses

```ts
export const ORCHESTRATOR_QUESTION_TASK_ENV
```

The task whose coder's question the orchestrator's turn answers: its `ask_supervisor` passes that question on.

<a id="interface-ORCHESTRATOR_WORKTREE_ENV"></a>

**`ORCHESTRATOR_WORKTREE_ENV`** · `packages/agent-factory/src/wave/orchestrator.ts:76` · constant · ×2 files · ×2 uses

```ts
export const ORCHESTRATOR_WORKTREE_ENV
```

<a id="interface-OrchestrationClosing"></a>

**`OrchestrationClosing`** · `packages/agent-factory/src/wave/orchestrator.ts:85-93` · type · ×2 files · ×3 uses

```ts
export type OrchestrationClosing
```

The orchestrator's closing of a wave, restated in full by every `orchestration_done`.

<a id="interface-RecordClosing"></a>

**`RecordClosing`** · `packages/agent-factory/src/wave/orchestrator.ts:96` · type · ×2 files · ×6 uses

```ts
export type RecordClosing
```

`orchestration_done`'s effect on a thread's closing handoff: checks it, stores its decisions in the wave's contract, answers the closing.

<a id="interface-ORCHESTRATION_DONE_TOOL"></a>

**`ORCHESTRATION_DONE_TOOL`** · `packages/agent-factory/src/wave/orchestrator.ts:71` · constant · ×1 files · ×6 uses

```ts
export const ORCHESTRATION_DONE_TOOL
```

<a id="interface-ORCHESTRATOR_TURN_LOCK"></a>

**`ORCHESTRATOR_TURN_LOCK`** · `packages/agent-factory/src/wave/orchestrator.ts:78` · constant · ×1 files · ×1 uses

```ts
export const ORCHESTRATOR_TURN_LOCK
```

In the orchestrator's directory: held while a turn runs, so views know one does.

<a id="interface-OrchestratingSituation"></a>

**`OrchestratingSituation`** · `packages/agent-factory/src/wave/orchestrator.ts:121-125` · type · ×1 files · ×1 uses

```ts
export type OrchestratingSituation
```

What the runner knows for an orchestrating turn: `before` the goal its last finished turn was given (null before one),
the wave's tasks with their states, and the started unfinished tasks of the open waves on its target (`running`).

<a id="interface-TurnDeps"></a>

**`TurnDeps`** · `packages/agent-factory/src/wave/orchestrator.ts:314` · type · ×1 files · ×5 uses

```ts
export type TurnDeps
```

<a id="interface-UntoldItems"></a>

**`UntoldItems`** · `packages/agent-factory/src/wave/orchestrator.ts:282-288` · interface · ×1 files · ×1 uses

```ts
export interface UntoldItems
```

<a id="interface-answerQuestion"></a>

**`answerQuestion`** · `packages/agent-factory/src/wave/orchestrator.ts:429-441` · function · ×1 files · ×1 uses

```ts
export async function answerQuestion(fold: WaveFold & { plan: string }, task: { id: string; key: string; question: string }, deps: TurnDeps): Promise<boolean>
```

The orchestrator's turn on the question of `task`'s coder in the wave `fold`; it answers with its own `tasks.message`
or passes the question on, so the turn's result holds no answer. False when cut short.

<a id="interface-relayChanges"></a>

**`relayChanges`** · `packages/agent-factory/src/wave/orchestrator.ts:473-488` · function · ×1 files · ×1 uses

```ts
export async function relayChanges(fold: WaveFold & { plan: string }, tasks: OrchestratingSituation["tasks"], reason: string, deps: TurnDeps): Promise<boolean | null>
```

The orchestrator's turn on the messages, contract changes, coders' handoffs and branch syncs its building wave was not told:
`reason` says what woke it (`relayReason`); it passes each change on to the coders it affects and acts on each handoff and sync. A closing it ends with is recorded as an
`orchestrated` event, so the report reads the closing after the plan changed. True: ran to its end (told recorded);
false: its pi failed; null: cut short.

<a id="interface-ruleOn"></a>

**`ruleOn`** · `packages/agent-factory/src/wave/orchestrator.ts:447-465` · function · ×1 files · ×1 uses

```ts
export async function ruleOn(fold: WaveFold & { plan: string }, task: { id: string; key: string } | null, detail: string, deps: TurnDeps): Promise<{ closing: OrchestrationClosing | null } | null>
```

The orchestrator's ruling turn on the block of `task` (null: the wave's rejection or failed suites, by `fold.reason`), `detail` what blocked it.
Answers the turn's closing (null: it ended without `orchestration_done`), null when cut short.

<a id="interface-runOrchestrator"></a>

**`runOrchestrator`** · `packages/agent-factory/src/wave/orchestrator.ts:409-423` · function · ×1 files · ×1 uses

```ts
export async function runOrchestrator(fold: WaveFold & { plan: string }, planDocument: string | null, deps: TurnDeps, situation: OrchestratingSituation): Promise<OrchestratorRun | null>
```

One orchestrating turn of the wave's orchestrator for the wave `fold`; `planDocument`: `plans.get`'s text, null for a store without a plan record. Null when cut short.

<a id="interface-untoldItems"></a>

**`untoldItems`** · `packages/agent-factory/src/wave/orchestrator.ts:291-298` · function · ×1 files · ×1 uses

```ts
export async function untoldItems(fold: WaveFold, events: readonly WaveEvent[]): Promise<UntoldItems>
```

What the wave's orchestrator was not told yet: what its next turn is given, and what a building wave's relay is for.

<a id="interface-OrchestratorRun"></a>

**`OrchestratorRun`** · `packages/agent-factory/src/wave/orchestrator.ts:99` · type · ×0 files · ×0 uses

```ts
export type OrchestratorRun
```

What an orchestrating turn produced: the last `orchestration_done` closing (null: it ended without one) and whether it edited.

<a id="interface-freeSlotLine"></a>

**`freeSlotLine`** · `packages/agent-factory/src/wave/orchestrator.ts:176-180` · function · ×0 files · ×0 uses

```ts
export async function freeSlotLine(): Promise<string>
```

The free pi-slots now; the caller's own turn holds one of them.

<a id="interface-orchestrationClosing"></a>

**`orchestrationClosing`** · `packages/agent-factory/src/wave/orchestrator.ts:105-115` · function · ×0 files · ×0 uses

```ts
export function orchestrationClosing(events: readonly PiEvent[]): OrchestrationClosing | null
```

The last successful `orchestration_done` closing in the orchestrator's events, null when it never called it.

<a id="interface-scoutsSection"></a>

**`scoutsSection`** · `packages/agent-factory/src/wave/orchestrator.ts:199-211` · function · ×0 files · ×0 uses

```ts
export async function scoutsSection(store: string): Promise<string[]>
```

The scouts' section: every scout of the plan's store with its state, starter, concern, questions, writes and report.

<a id="interface-untoldTaskHandoffs"></a>

**`untoldTaskHandoffs`** · `packages/agent-factory/src/wave/orchestrator.ts:264-280` · function · ×0 files · ×0 uses

```ts
export async function untoldTaskHandoffs(fold: WaveFold, events: readonly WaveEvent[]): Promise<{ key: string; title: string; handoff: string; at: string }[]>
```

The handoffs of the wave's started tasks no turn of its orchestrator was told yet (contract coder-handoffs); `events` its log.
A task not cancelled has one once its report holds one, whatever its state; a `done` task without one has `NO_HANDOFF`.
