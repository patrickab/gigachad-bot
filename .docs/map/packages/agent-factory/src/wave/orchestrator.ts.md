# `packages/agent-factory/src/wave/orchestrator.ts`

Runs the turns of a wave's orchestrator, the agent that turns the wave's goal into tasks and steers its coders.

Each wave with a goal has one orchestrator session, resumed for every turn. The wave's runner calls it to plan the wave, to answer a coder's question, to rule on a blocked task, a rejected wave or a wave whose full suite failed, to pass changes on while the wave builds, and to write the changelog entry once the review passed. Every turn first tells the agent what happened since its last one; planning, ruling and relay turns can end with a structured closing that the plan report reads.

Consumes:
- A reading folder (a bare pooled checkout, no pi-slot) at the wave branch's tip as the turn starts, with the wave's cross-repository dependencies linked
- The plan's memory store: contracts and the list of scouts with their report paths; the index of the waves around this one is fetched by the runner and passed in
- The repository map at the wave's base: its index goes into the system prompt, the views of the directories the goal names into the brief
- The wave's log, its sync records and its coders' sessions, for what the orchestrator was not told yet
- The closing's schema, used as the turn's output schema, and its recorder, both of `orchestration-closing.ts`
- The settings stored with the wave when it was declared, for its tier and models: a later change of the repository's settings does not reach it
- The output notice rule of `task/output-limits.ts`, applied to a thread between two steps
- The recorded commands of the wave, read only while a task's session says it is running, for the tests its coder repeats slowly without a pass

Provides:
- A planning turn whose brief holds the goal, tasks, the wave's listed contracts in full, the index of the waves around it, running work and scouts
- The turns for a coder's question, for a ruling and for relaying changes to a building wave
- The changelog entry of a reviewed wave, empty when the orchestrator gave no usable one
- The list of untold items, which also tells the runner whether a relay turn has something to say
- The name of the turn lock that the views rely on

Invariants:
- One turn at a time per wave, guarded by the turn lock; views read that lock to know a turn runs
- Items are marked told only after a turn ran to its end; a cut short or failed turn gives them again
- The orchestrator's answer to a coder's question reaches the coder only through tasks.message: neither the turn's reply text nor the factory answers for it
- Every turn kind runs on the same tier and thinking level, since a changed level within a session loses its prompt cache
- Each closing restates the whole closing in full, because the plan report reads the last one

State:
- The orchestrator directory of the wave: the session, brief.md, the turn lock and `report-<task key>.md` for each report too long for a turn
- Launches with what each turn works on, told marks and a relay turn's closing are events in the wave's log

Facts:
- Only a planning turn reports the files it changed to its caller; ruling, relay, answer and changelog turns drop that information
- A goal that names no file or directory of the map runs on the huge tier instead of the wave's stored orchestrator tier
- orchestration_done is no tool: the thread ends with its parameters as a structured answer, and the prompt's last line says so
- Answer and relay turns end with an answer whose `closing` is optional, given only when the plan changed; orchestrating and ruling turns require the closing
- The changelog entry is first asked outside the conversation, without the turn lock or a launch event, so later turns pay nothing for it; a normal turn runs only when that gives none
- A closing the recorder refuses goes back to the thread; still refused after the bounded rounds, the turn counts as unclosed; other errors propagate
- A thread created without a step hook gets no output notice
- A coder's handoff is due for the next turn as soon as its report holds a labelled one, while its checks and review still run, but need not start a turn at once; a report without a label is told once the task is done, and only a done task whose coder wrote nothing is told as having no handoff
- The coder's report is told whole; of a done task whose coder wrote on after its labelled report, both that report and the final message
- A report over the limit loses its middle, as a handoff stands at its end; the turn names the file with the whole text, because the orchestrator has no action that shows a task's messages
- A handoff's time is taken from the first report, so later rounds do not restart how long it has waited
- A wave's brief names the unmerged waves whose commits its branch holds; one an earlier release started holds their changes in one stack commit, which the brief says because git log does not show their commits
- A session that ran on a Pi process has no thread: a turn other than planning opens the new one with the last brief.md as written, whose task states may be old
- A report of a repeated test is given only while its task is running: one whose streak or task ended before a turn was told is dropped
- The brief holds no text of another wave's contracts or goal, unless this wave lists the contract itself: the agent reads them on demand

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/pool/test-streaks.ts`](../pool/test-streaks.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](orchestration-closing.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](orchestration-closing.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`orchestratorHome`](#interface-orchestratorHome) | function | ×3 | ×3 | The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's… | `packages/agent-factory/src/wave/orchestrator.ts:90-92` |
| [`OrchestrationClosing`](#interface-OrchestrationClosing) | type | ×2 | ×3 | The orchestrator's closing of a wave, restated in full by every `orchestration_done`. | `packages/agent-factory/src/wave/orchestrator.ts:95-103` |
| [`ORCHESTRATOR_TURN_LOCK`](#interface-ORCHESTRATOR_TURN_LOCK) | constant | ×1 | ×1 | In the orchestrator's directory: held while a turn runs, so views know one does. | `packages/agent-factory/src/wave/orchestrator.ts:88` |
| [`OrchestratingSituation`](#interface-OrchestratingSituation) | type | ×1 | ×1 | What the runner knows for an orchestrating turn: `before` the goal its last finished turn was given (null before one),… | `packages/agent-factory/src/wave/orchestrator.ts:112-116` |
| [`TurnDeps`](#interface-TurnDeps) | type | ×1 | ×5 |  | `packages/agent-factory/src/wave/orchestrator.ts:357` |
| [`UntoldItems`](#interface-UntoldItems) | interface | ×1 | ×1 |  | `packages/agent-factory/src/wave/orchestrator.ts:311-318` |
| [`answerQuestion`](#interface-answerQuestion) | function | ×1 | ×1 | The orchestrator's turn on the question of `task`'s coder in the wave `fold`; it answers with its own `tasks.message`… | `packages/agent-factory/src/wave/orchestrator.ts:516-528` |
| [`relayChanges`](#interface-relayChanges) | function | ×1 | ×1 | The orchestrator's turn on the messages, contract changes, coders' handoffs, central branch syncs and repeated slow… | `packages/agent-factory/src/wave/orchestrator.ts:560-574` |
| [`ruleOn`](#interface-ruleOn) | function | ×1 | ×1 | The orchestrator's ruling turn on the block of `task` (null: the wave's rejection or failed suites, by `fold.reason`),… | `packages/agent-factory/src/wave/orchestrator.ts:534-552` |
| [`runOrchestrator`](#interface-runOrchestrator) | function | ×1 | ×1 | One orchestrating turn of the wave's orchestrator for the wave `fold`; `surroundings`: the index of the waves around… | `packages/agent-factory/src/wave/orchestrator.ts:496-510` |
| [`untoldItems`](#interface-untoldItems) | function | ×1 | ×1 | What the wave's orchestrator was not told yet: what its next turn is given, and what a building wave's relay is for. | `packages/agent-factory/src/wave/orchestrator.ts:321-330` |
| [`writeChangelog`](#interface-writeChangelog) | function | ×1 | ×1 | The changelog entry of the reviewed wave, from what its orchestrator's session knows: "" when it gave no usable one,… | `packages/agent-factory/src/wave/orchestrator.ts:580-597` |
| [`OrchestratorRun`](#interface-OrchestratorRun) | type | ×0 | ×0 | What an orchestrating turn produced: the last `orchestration_done` closing (null: it ended without one) and whether it… | `packages/agent-factory/src/wave/orchestrator.ts:106` |
| [`freeSlotLine`](#interface-freeSlotLine) | function | ×0 | ×0 | The free pi-slots now. | `packages/agent-factory/src/wave/orchestrator.ts:161-165` |
| [`scoutsSection`](#interface-scoutsSection) | function | ×0 | ×0 | The scouts' section: every scout of the plan's store with its state, starter, concern, questions, writes and report. | `packages/agent-factory/src/wave/orchestrator.ts:184-196` |

<a id="interface-orchestratorHome"></a>

**`orchestratorHome`** · `packages/agent-factory/src/wave/orchestrator.ts:90-92` · function · ×3 files · ×3 uses

```ts
export function orchestratorHome(waveId: string): { dir: string; sessionId: string }
```

The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's reviews; the id holds the wave, so `findSession` finds this wave's session.

<a id="interface-OrchestrationClosing"></a>

**`OrchestrationClosing`** · `packages/agent-factory/src/wave/orchestrator.ts:95-103` · type · ×2 files · ×3 uses

```ts
export type OrchestrationClosing
```

The orchestrator's closing of a wave, restated in full by every `orchestration_done`.

<a id="interface-ORCHESTRATOR_TURN_LOCK"></a>

**`ORCHESTRATOR_TURN_LOCK`** · `packages/agent-factory/src/wave/orchestrator.ts:88` · constant · ×1 files · ×1 uses

```ts
export const ORCHESTRATOR_TURN_LOCK
```

In the orchestrator's directory: held while a turn runs, so views know one does.

<a id="interface-OrchestratingSituation"></a>

**`OrchestratingSituation`** · `packages/agent-factory/src/wave/orchestrator.ts:112-116` · type · ×1 files · ×1 uses

```ts
export type OrchestratingSituation
```

What the runner knows for an orchestrating turn: `before` the goal its last finished turn was given (null before one),
the wave's tasks with their states, and the started unfinished tasks of the open waves on its target (`running`).

<a id="interface-TurnDeps"></a>

**`TurnDeps`** · `packages/agent-factory/src/wave/orchestrator.ts:357` · type · ×1 files · ×5 uses

```ts
export type TurnDeps
```

<a id="interface-UntoldItems"></a>

**`UntoldItems`** · `packages/agent-factory/src/wave/orchestrator.ts:311-318` · interface · ×1 files · ×1 uses

```ts
export interface UntoldItems
```

<a id="interface-answerQuestion"></a>

**`answerQuestion`** · `packages/agent-factory/src/wave/orchestrator.ts:516-528` · function · ×1 files · ×1 uses

```ts
export async function answerQuestion(fold: WaveFold & { plan: string }, task: { id: string; key: string; question: string }, deps: TurnDeps): Promise<boolean>
```

The orchestrator's turn on the question of `task`'s coder in the wave `fold`; it answers with its own `tasks.message`
or passes the question on, so the turn's result holds no answer. False when cut short.

<a id="interface-relayChanges"></a>

**`relayChanges`** · `packages/agent-factory/src/wave/orchestrator.ts:560-574` · function · ×1 files · ×1 uses

```ts
export async function relayChanges(fold: WaveFold & { plan: string }, tasks: OrchestratingSituation["tasks"], reason: string, deps: TurnDeps): Promise<boolean | null>
```

The orchestrator's turn on the messages, contract changes, coders' handoffs, central branch syncs and repeated slow tests its building wave was not told:
`reason` says what woke it (`relayReason`); it passes each change on to the coders it affects and acts on each handoff and sync. A closing it ends with is recorded as an
`orchestrated` event, so the report reads the closing after the plan changed. True: ran to its end (told recorded);
false: its pi failed; null: cut short.

<a id="interface-ruleOn"></a>

**`ruleOn`** · `packages/agent-factory/src/wave/orchestrator.ts:534-552` · function · ×1 files · ×1 uses

```ts
export async function ruleOn(fold: WaveFold & { plan: string }, task: { id: string; key: string } | null, detail: string, deps: TurnDeps): Promise<{ closing: OrchestrationClosing | null } | null>
```

The orchestrator's ruling turn on the block of `task` (null: the wave's rejection or failed suites, by `fold.reason`), `detail` what blocked it.
Answers the turn's closing (null: it ended without `orchestration_done`), null when cut short.

<a id="interface-runOrchestrator"></a>

**`runOrchestrator`** · `packages/agent-factory/src/wave/orchestrator.ts:496-510` · function · ×1 files · ×1 uses

```ts
export async function runOrchestrator(fold: WaveFold & { plan: string }, surroundings: string | null, deps: TurnDeps, situation: OrchestratingSituation): Promise<OrchestratorRun | null>
```

One orchestrating turn of the wave's orchestrator for the wave `fold`; `surroundings`: the index of the waves around it, null for a store without a plan record. Null when cut short.

<a id="interface-untoldItems"></a>

**`untoldItems`** · `packages/agent-factory/src/wave/orchestrator.ts:321-330` · function · ×1 files · ×1 uses

```ts
export async function untoldItems(fold: WaveFold, events: readonly WaveEvent[]): Promise<UntoldItems>
```

What the wave's orchestrator was not told yet: what its next turn is given, and what a building wave's relay is for.

<a id="interface-writeChangelog"></a>

**`writeChangelog`** · `packages/agent-factory/src/wave/orchestrator.ts:580-597` · function · ×1 files · ×1 uses

```ts
export async function writeChangelog(fold: WaveFold & { plan: string }, deps: TurnDeps): Promise<string | null>
```

The changelog entry of the reviewed wave, from what its orchestrator's session knows: "" when it gave no usable one,
null when cut short. It leaves nothing in the session, so its later turns pay nothing for it, unless it takes a turn.

<a id="interface-OrchestratorRun"></a>

**`OrchestratorRun`** · `packages/agent-factory/src/wave/orchestrator.ts:106` · type · ×0 files · ×0 uses

```ts
export type OrchestratorRun
```

What an orchestrating turn produced: the last `orchestration_done` closing (null: it ended without one) and whether it edited.

<a id="interface-freeSlotLine"></a>

**`freeSlotLine`** · `packages/agent-factory/src/wave/orchestrator.ts:161-165` · function · ×0 files · ×0 uses

```ts
export async function freeSlotLine(): Promise<string>
```

The free pi-slots now.

<a id="interface-scoutsSection"></a>

**`scoutsSection`** · `packages/agent-factory/src/wave/orchestrator.ts:184-196` · function · ×0 files · ×0 uses

```ts
export async function scoutsSection(store: string): Promise<string[]>
```

The scouts' section: every scout of the plan's store with its state, starter, concern, questions, writes and report.
