# `packages/agent-factory/src/wave/orchestrator.ts`

Runs the turns of a wave's orchestrator, the agent that turns the wave's goal into tasks and steers its coders.

Each wave with a goal has one orchestrator session, resumed for every turn. The wave's runner calls it to plan the wave, to rule on a blocked task, a rejected wave, a failed full suite or a disputed review finding (one whoever fixed rejected and the reviewer kept open), to answer coders' questions, pass changes and messages on and get a wave that stands still going again, and, once the review passed, to write the message of the wave's commit, its changelog entry and a summary for the user. Every turn but the one on a disputed finding first tells the agent what happened since its last one; planning, block or wave ruling and relay turns can end with a closing, handed over by tool, that the plan report reads.

Consumes:
- A reading folder (a bare pooled checkout, no pi-slot) at the wave branch's tip as the turn starts, with the wave's cross-repository dependencies linked
- The plan's memory store: contracts and the list of scouts with their report paths; the index of the waves around this one is fetched by the runner and passed in
- The repository map at the tip of the wave's branch: its index goes into the system prompt; the views of the wave's `reads`, else those its goal names (`goalMap`), into the brief
- The wave's log, its sync records and its coders' sessions, for what the orchestrator was not told yet
- The `orchestration_done`, `wave_changelog` and `rule_on_findings` contracts of `agent-definitions/contracts` and the closing's recorder of `orchestration-closing.ts`
- The changelog format and the check of a commit message of `task/commitmsg.ts`
- The settings stored with the wave when it was declared, for its tier and models: a later change of the repository's settings does not reach it
- The output notice rule of `task/output-limits.ts`, applied to a thread between two steps
- The recorded commands of the wave, read only while a task's session says it is running, for the tests its coder repeats slowly without a pass
- The message pools, through their client: what waits at the orchestrator's address is fetched as a turn starts
- The user's story format file, put into the question for the summary; without the file the question names no format

Provides:
- A planning turn whose brief holds the goal, tasks, the wave's listed contracts in full, the index of the waves around it, running work and scouts; the scouts that update the map for a wave are left out
- The turns for a ruling and for relaying messages, coders' questions among them, and changes
- A turn on the disputed findings of a task or wave review alone, answering its rulings, none without an accepted hand-over
- A relay turn given its wave's standstill reads why, on which tasks, what helps and which waves wait, and records that standstill as told
- The texts of a reviewed wave: its commit message, absent when none valid was given; its changelog entry, empty when there is none usable or the repository keeps no changelog; its Markdown summary for the user, absent when none was given
- The receiver's check of `wave_changelog`, which refuses a missing commit message or one no commit may carry
- The list of untold items, which also tells the runner whether a relay turn has something to say
- The pool messages no settled turn was given (`waitingPoolMessages`), which confirms on the way those a turn was given
- One `orchestrator_turn` run fact per launched turn, and one for the changelog question asked outside the conversation when the session already has a thread: what woke it, its own usage, whether it changed or told something
- The map views in a planning turn's brief are logged in the plan's map use under the orchestrator's session, with the wave's id as run

Invariants:
- One turn at a time per wave, guarded by the turn lock; views read that lock to know a turn runs
- Items are marked told only after a turn ran to its end; a cut short or failed turn gives them again
- The orchestrator answers a coder's question with its message tool: neither the turn's closing text nor the factory answers for it
- Every turn kind runs on the same tier and thinking level, since a changed level within a session loses its prompt cache
- Each closing states its lists whole, because the plan report reads the last one; its decisions are only the changes to those in force, so a turn that can close is told their keys
- The ids of a turn's pool messages are logged as told before they are confirmed: after a lost confirmation the log tells that they were handled
- No turn starts while the pools are unreachable: with only them unreachable it rejects, with the engine unreachable too it ends as a failed turn without a launch event

State:
- The orchestrator directory of the wave: the session, brief.md, the turn lock and `report-<task key>.md` for each report too long for a turn
- Launches with what each turn works on, told marks and a relay turn's closing are events in the wave's log

Facts:
- A turn on disputed findings cannot close and is told nothing untold, so that still wakes the orchestrator afterwards; the pools are still read, since without them it could not hand over
- Rulings accepted by a turn whose runner died before recording them are taken from the hand-over, without a new turn, when they name exactly the disputed findings
- Only a planning turn reports the files it changed to its caller; ruling, relay and changelog turns drop that information
- A goal that names no file or directory of the map (checked at the wave's base) runs on the huge tier instead of the wave's stored orchestrator tier, also where its `reads` or findings give it views
- Planning turns and rulings on a block or the wave require a call of `orchestration_done`, a turn on disputed findings one of `rule_on_findings` and a changelog turn one of `wave_changelog`; on a relay turn the closing is optional, asked for only when the plan or its `plan_complete` changed
- A closing is checked as it is handed over and recorded once the turn ended; a refused one goes back to the thread, and after the refusal limit the turn settles without a closing
- A turn that lacks a required hand-over is asked for it once, then settles without it
- A turn that is to hand over on a thread started without the contract's tool ends failed
- Commit message, entry and summary are asked in one question outside the conversation, answered in the shape of `wave_changelog`, without the turn lock or a launch event, so later turns pay nothing for it
- A normal changelog turn runs when that question gave no commit message a commit may carry, also for a repository without a changelog; it asks for the message and, with a changelog, the entry, and keeps the question's summary: the summary never costs a turn
- A changelog turn does not wait for a rate limit to reset: the wave goes on without the texts
- A thread created without a step hook gets no output notice
- A coder's handoff (its hand-over as text) is due for the next turn as soon as the coder handed over, while its checks and review still run, but need not start a turn at once, and starts none by itself when it leaves nothing open and the plan is complete; without a hand-over a task is told only once it is done, with its final message, and only a done task whose coder wrote nothing is told as having no handoff
- The coder's report is told whole; of a done task whose coder wrote on after its hand-over, both that hand-over and the final message
- A report over the limit loses its middle, as what a hand-over leaves open stands at its beginning; the turn names the file with the whole text, because the orchestrator has no action that shows a task's messages
- A handoff's time is that of the first hand-over since the coder's last question, so later rounds do not restart how long it has waited
- A wave's brief names the built, unmerged waves of its repository whose commits its branch holds
- A report of a repeated test is given only while its task is running: one whose streak or task ended before a turn was told is dropped
- The brief holds no text of another wave's contracts or goal, unless this wave lists the contract itself: the agent reads them on demand
- A relay turn of a wave not yet building logs no `orchestrated` event, though an accepted closing's decisions are stored: its orchestrating turn is still to come
- A turn whose agent never started (engine unreachable, start refused) leaves no run fact, although its launch event is in the wave's log
- A changelog question that gave no valid commit message is followed by a changelog turn, so one wave can leave two run facts
- When the session cannot be read after a turn, its fact has unknown usage and calls; the turn itself goes on
- The question outside the conversation holds the reports of the wave's final reviews and the untold handoffs but does not mark these told, as the session keeps nothing of it; the changelog turn that replaces it gets the handoffs like any turn

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](../agents/subagents.ts.md)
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
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](orchestration-closing.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](orchestration-closing.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`orchestratorHome`](orchestrator-session.ts.md#interface-orchestratorHome) | re-export | ×3 | ×4 | from packages/agent-factory/src/wave/orchestrator-session.ts | `packages/agent-factory/src/wave/orchestrator.ts:107` |
| [`OrchestrationClosing`](#interface-OrchestrationClosing) | type | ×2 | ×3 | The orchestrator's closing of a wave, restated in full by every `orchestration_done`; its decisions stand in the wave's… | `packages/agent-factory/src/wave/orchestrator.ts:113-123` |
| [`PoolsUnreachableError`](#interface-PoolsUnreachableError) | class | ×2 | ×3 | The process that holds the message pools gave no answer: whether something waits for the orchestrator is unknown. | `packages/agent-factory/src/wave/orchestrator.ts:351` |
| [`OrchestratingSituation`](#interface-OrchestratingSituation) | type | ×1 | ×1 | What the runner knows for an orchestrating turn: `reason` what woke it, `before` the goal its last finished turn was… | `packages/agent-factory/src/wave/orchestrator.ts:132-137` |
| [`TurnDeps`](#interface-TurnDeps) | type | ×1 | ×4 |  | `packages/agent-factory/src/wave/orchestrator.ts:416` |
| [`UntoldItems`](#interface-UntoldItems) | interface | ×1 | ×3 |  | `packages/agent-factory/src/wave/orchestrator.ts:340-346` |
| [`WakeUp`](#interface-WakeUp) | type | ×1 | ×4 | Why a relay turn runs: `reason` is recorded, `because` is what the orchestrator reads. | `packages/agent-factory/src/wave/orchestrator.ts:140` |
| [`WaveTexts`](#interface-WaveTexts) | type | ×1 | ×1 | What the orchestrator writes about its reviewed wave: `entry` "" when it gave no usable one, `summary` and `commit`… | `packages/agent-factory/src/wave/orchestrator.ts:772` |
| [`checkWaveChangelog`](#interface-checkWaveChangelog) | constant | ×1 | ×1 | The receiver's check of `wave_changelog`. | `packages/agent-factory/src/wave/orchestrator.ts:781` |
| [`reachPools`](#interface-reachPools) | function | ×1 | ×1 | What `access` to the message pools answers; its failure is a `PoolsUnreachableError`. | `packages/agent-factory/src/wave/orchestrator.ts:370-376` |
| [`relayChanges`](#interface-relayChanges) | function | ×1 | ×1 | The orchestrator's turn on the messages, contract changes, coders' handoffs, central branch syncs and repeated slow… | `packages/agent-factory/src/wave/orchestrator.ts:740-755` |
| [`ruleOn`](#interface-ruleOn) | function | ×1 | ×1 | The orchestrator's ruling turn on the block of `task` (null: the wave's rejection or failed suites, by `fold.reason`),… | `packages/agent-factory/src/wave/orchestrator.ts:667-676` |
| [`ruleOnFindings`](#interface-ruleOnFindings) | function | ×1 | ×1 | The orchestrator's turn on the disputed findings of `review` (`findingsToRuleOn`), and on nothing else. Answers its… | `packages/agent-factory/src/wave/orchestrator.ts:711-719` |
| [`runOrchestrator`](#interface-runOrchestrator) | function | ×1 | ×1 | One orchestrating turn of the wave's orchestrator for the wave `fold`; `surroundings`: the index of the waves around… | `packages/agent-factory/src/wave/orchestrator.ts:647-661` |
| [`untoldItems`](#interface-untoldItems) | function | ×1 | ×1 | What the wave's log and its tasks hold that its orchestrator was not told yet; pool messages: `waitingPoolMessages`. | `packages/agent-factory/src/wave/orchestrator.ts:379-387` |
| [`waitingPoolMessages`](#interface-waitingPoolMessages) | function | ×1 | ×1 | The pool messages no settled turn of the wave's orchestrator was given yet, oldest first; `events` its log. Confirms… | `packages/agent-factory/src/wave/orchestrator.ts:359-367` |
| [`writeChangelog`](#interface-writeChangelog) | function | ×1 | ×1 | The commit message of the reviewed wave, its changelog entry and its summary for the user, from what its orchestrator's… | `packages/agent-factory/src/wave/orchestrator.ts:834-867` |
| [`ORCHESTRATOR_TURN_LOCK`](orchestrator-session.ts.md#interface-ORCHESTRATOR_TURN_LOCK) | re-export | ×0 | ×0 | from packages/agent-factory/src/wave/orchestrator-session.ts | `packages/agent-factory/src/wave/orchestrator.ts:107` |
| [`OrchestratorRun`](#interface-OrchestratorRun) | type | ×0 | ×0 | What an orchestrating turn produced: the last `orchestration_done` closing (null: it ended without one) and whether it… | `packages/agent-factory/src/wave/orchestrator.ts:126` |
| [`betweenSteps`](#interface-betweenSteps) | function | ×0 | ×0 | Between two steps the turn reads its due output notice and what `takeMessages` answers. From the step that calls… | `packages/agent-factory/src/wave/orchestrator.ts:492-502` |
| [`freeSlotLine`](#interface-freeSlotLine) | function | ×0 | ×0 | The free pi-slots now. | `packages/agent-factory/src/wave/orchestrator.ts:184-188` |
| [`scoutsSection`](#interface-scoutsSection) | function | ×0 | ×0 | The scouts' section: every scout of the plan's store but the waves' map updates, with its type, state, starter,… | `packages/agent-factory/src/wave/orchestrator.ts:207-219` |
| [`takeNewMessages`](#interface-takeNewMessages) | function | ×0 | ×0 | Takes the pool messages that arrived during a turn, for its next step, and adds them to `given`, those the turn was… | `packages/agent-factory/src/wave/orchestrator.ts:474-486` |

<a id="interface-orchestratorHome"></a>

**`orchestratorHome`** · `packages/agent-factory/src/wave/orchestrator.ts:107` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md#interface-orchestratorHome)

<a id="interface-OrchestrationClosing"></a>

**`OrchestrationClosing`** · `packages/agent-factory/src/wave/orchestrator.ts:113-123` · type · ×2 files · ×3 uses

```ts
export type OrchestrationClosing
```

The orchestrator's closing of a wave, restated in full by every `orchestration_done`; its decisions stand in the wave's contract.

<a id="interface-PoolsUnreachableError"></a>

**`PoolsUnreachableError`** · `packages/agent-factory/src/wave/orchestrator.ts:351` · class · ×2 files · ×3 uses

```ts
export class PoolsUnreachableError extends Error
```

The process that holds the message pools gave no answer: whether something waits for the orchestrator is unknown.

<a id="interface-OrchestratingSituation"></a>

**`OrchestratingSituation`** · `packages/agent-factory/src/wave/orchestrator.ts:132-137` · type · ×1 files · ×1 uses

```ts
export type OrchestratingSituation
```

What the runner knows for an orchestrating turn: `reason` what woke it, `before` the goal its last finished turn was given (null before one),
the wave's tasks with their states, and the started unfinished tasks of the open waves on its target (`running`).

<a id="interface-TurnDeps"></a>

**`TurnDeps`** · `packages/agent-factory/src/wave/orchestrator.ts:416` · type · ×1 files · ×4 uses

```ts
export type TurnDeps
```

<a id="interface-UntoldItems"></a>

**`UntoldItems`** · `packages/agent-factory/src/wave/orchestrator.ts:340-346` · interface · ×1 files · ×3 uses

```ts
export interface UntoldItems
```

<a id="interface-WakeUp"></a>

**`WakeUp`** · `packages/agent-factory/src/wave/orchestrator.ts:140` · type · ×1 files · ×4 uses

```ts
export type WakeUp
```

Why a relay turn runs: `reason` is recorded, `because` is what the orchestrator reads.

<a id="interface-WaveTexts"></a>

**`WaveTexts`** · `packages/agent-factory/src/wave/orchestrator.ts:772` · type · ×1 files · ×1 uses

```ts
export type WaveTexts
```

What the orchestrator writes about its reviewed wave: `entry` "" when it gave no usable one, `summary` and `commit` absent when it gave none.

<a id="interface-checkWaveChangelog"></a>

**`checkWaveChangelog`** · `packages/agent-factory/src/wave/orchestrator.ts:781` · constant · ×1 files · ×1 uses

```ts
export const checkWaveChangelog
```

The receiver's check of `wave_changelog`.

<a id="interface-reachPools"></a>

**`reachPools`** · `packages/agent-factory/src/wave/orchestrator.ts:370-376` · function · ×1 files · ×1 uses

```ts
export async function reachPools<Answer>(access: () => Promise<Answer>): Promise<Answer>
```

What `access` to the message pools answers; its failure is a `PoolsUnreachableError`.

<a id="interface-relayChanges"></a>

**`relayChanges`** · `packages/agent-factory/src/wave/orchestrator.ts:740-755` · function · ×1 files · ×1 uses

```ts
export async function relayChanges(fold: WaveFold & { plan: string }, tasks: OrchestratingSituation["tasks"], wakeUp: WakeUp, deps: TurnDeps, standstill: Standstill | null = null): Promise<boolean | null>
```

The orchestrator's turn on the messages, contract changes, coders' handoffs, central branch syncs and repeated slow tests it was not told,
while its wave builds, or while an orchestrating turn waits for its own question or a conflict's task:
`wakeUp` says what woke it (`relayTurn`); it passes each change on to the coders it affects and acts on each handoff and sync. A closing it ends with is recorded as a
building wave's `orchestrated` event, `standstill` (why the wave stands still as the turn launches) as told, so the report reads the closing after the plan changed; else the orchestrating turn is still to come. True: ran to its end (told recorded);
false: its pi failed; null: cut short.

<a id="interface-ruleOn"></a>

**`ruleOn`** · `packages/agent-factory/src/wave/orchestrator.ts:667-676` · function · ×1 files · ×1 uses

```ts
export async function ruleOn(fold: WaveFold & { plan: string }, task: { id: string; key: string } | null, detail: string, deps: TurnDeps): Promise<{ closing: OrchestrationClosing | null } | null>
```

The orchestrator's ruling turn on the block of `task` (null: the wave's rejection or failed suites, by `fold.reason`), `detail` what blocked it.
Answers the turn's closing (null: it ended without `orchestration_done`), null when cut short.

<a id="interface-ruleOnFindings"></a>

**`ruleOnFindings`** · `packages/agent-factory/src/wave/orchestrator.ts:711-719` · function · ×1 files · ×1 uses

```ts
export async function ruleOnFindings(fold: WaveFold & { plan: string }, review: WaveTaskReview | WaveFinalReview, deps: TurnDeps): Promise<FindingRuling[] | null>
```

The orchestrator's turn on the disputed findings of `review` (`findingsToRuleOn`), and on nothing else. Answers its rulings,
none when it ended without an accepted hand-over; null when cut short.

<a id="interface-runOrchestrator"></a>

**`runOrchestrator`** · `packages/agent-factory/src/wave/orchestrator.ts:647-661` · function · ×1 files · ×1 uses

```ts
export async function runOrchestrator(fold: WaveFold & { plan: string }, surroundings: string | null, deps: TurnDeps, situation: OrchestratingSituation): Promise<OrchestratorRun | null>
```

One orchestrating turn of the wave's orchestrator for the wave `fold`; `surroundings`: the index of the waves around it, null for a store without a plan record. Null when cut short.

<a id="interface-untoldItems"></a>

**`untoldItems`** · `packages/agent-factory/src/wave/orchestrator.ts:379-387` · function · ×1 files · ×1 uses

```ts
export async function untoldItems(fold: WaveFold, events: readonly WaveEvent[]): Promise<UntoldItems>
```

What the wave's log and its tasks hold that its orchestrator was not told yet; pool messages: `waitingPoolMessages`.

<a id="interface-waitingPoolMessages"></a>

**`waitingPoolMessages`** · `packages/agent-factory/src/wave/orchestrator.ts:359-367` · function · ×1 files · ×1 uses

```ts
export async function waitingPoolMessages(wave: string, events: readonly WaveEvent[]): Promise<PendingMessage[]>
```

The pool messages no settled turn of the wave's orchestrator was given yet, oldest first; `events` its log. Confirms
those a turn was given.

<a id="interface-writeChangelog"></a>

**`writeChangelog`** · `packages/agent-factory/src/wave/orchestrator.ts:834-867` · function · ×1 files · ×1 uses

```ts
export async function writeChangelog(fold: WaveFold & { plan: string }, deps: TurnDeps, keepsChangelog = true): Promise<WaveTexts | null>
```

The commit message of the reviewed wave, its changelog entry and its summary for the user, from what its orchestrator's session knows, the
reports of its reviews and the handoffs it was not told yet; null when cut short. Without `keepsChangelog` no entry.
It leaves nothing in the session, so its later turns pay nothing for it, unless the commit message takes a turn, which hands over the entry too.

<a id="interface-ORCHESTRATOR_TURN_LOCK"></a>

**`ORCHESTRATOR_TURN_LOCK`** · `packages/agent-factory/src/wave/orchestrator.ts:107` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md#interface-ORCHESTRATOR_TURN_LOCK)

<a id="interface-OrchestratorRun"></a>

**`OrchestratorRun`** · `packages/agent-factory/src/wave/orchestrator.ts:126` · type · ×0 files · ×0 uses

```ts
export type OrchestratorRun
```

What an orchestrating turn produced: the last `orchestration_done` closing (null: it ended without one) and whether it edited.

<a id="interface-betweenSteps"></a>

**`betweenSteps`** · `packages/agent-factory/src/wave/orchestrator.ts:492-502` · function · ×0 files · ×0 uses

```ts
export function betweenSteps(takeMessages: () => Promise<string | null>, handOverTool: string): (step: RunStep) => Promise<StepDecision>
```

Between two steps the turn reads its due output notice and what `takeMessages` answers. From the step that calls
`handOverTool` on it takes no messages: they are for the next turn, which can still act on them.

<a id="interface-freeSlotLine"></a>

**`freeSlotLine`** · `packages/agent-factory/src/wave/orchestrator.ts:184-188` · function · ×0 files · ×0 uses

```ts
export async function freeSlotLine(): Promise<string>
```

The free pi-slots now.

<a id="interface-scoutsSection"></a>

**`scoutsSection`** · `packages/agent-factory/src/wave/orchestrator.ts:207-219` · function · ×0 files · ×0 uses

```ts
export async function scoutsSection(store: string): Promise<string[]>
```

The scouts' section: every scout of the plan's store but the waves' map updates, with its type, state, starter, concern, questions, writes and report.

<a id="interface-takeNewMessages"></a>

**`takeNewMessages`** · `packages/agent-factory/src/wave/orchestrator.ts:474-486` · function · ×0 files · ×0 uses

```ts
export async function takeNewMessages(wave: string, given: PendingMessage[], log: (text: string) => void): Promise<string | null>
```

Takes the pool messages that arrived during a turn, for its next step, and adds them to `given`, those the turn was told.
A failure is only logged: the messages stay for the next step or turn.
