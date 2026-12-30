# `packages/agent-factory/src/wave/orchestrator-session.ts`

Reads back a wave orchestrator's session: its turns, tool calls, usage, current work and answers to coders' questions.

The orchestrator is the agent that plans a wave and steers its coders. The wave views, the orchestrator listings and the plan report use this reading to show what it did and what it is doing now. It also says where that session lies and what one wake-up of it did and cost. It only reads; running the turns is orchestrator.ts's work.

Consumes:
- The session's entries, in one shape whether they come from a Pi session file or an engine thread's transcript
- The text in which harness-bridge shows an agent a pool question, quoted in the turns' prompts, and the result text of the pool tool's `reply`
- The session cache of the task views, which stores its turns together with its summary
- The wave's log: orchestrator launches carry what each turn works on, task events give the asking task's id
- The views of the wave's started tasks, for a question no turn was given yet
- The lock in the orchestrator's directory that is held while a turn runs

Provides:
- One read of the session per look, null before the first turn
- Every question a coder asked the orchestrator with the orchestrator's answer, empty when it gave none, also when the owner or supervisor answered
- The test whether a call adds tasks to the wave, shared with the wave's role figures
- The home of the session's directory, id and turn lock name; orchestrator.ts passes them on to other areas
- The turns that began since a given time, the usage of what was asked outside the conversation, and whether a call changed or told something, for the run fact of a wake-up

Invariants:
- An answer is a `reply` to the question or a tasks.message to its task while it was open; a refused call delivered nothing and the turn's last message reaches no coder
- What a turn works on comes from the recorded launches, never from the prompt text
- The message pools are never asked: a look must work without the tool server, and the pools delete old messages
- A changed shape of a turn raises `SNAPSHOT_VERSION`, else turns cached on disk in the old shape are answered
- Only what the session's entries alone say is cached; what depends on the wave's log, the task views or the turn lock is worked out on every look
- The changing `factory` actions named here equal those with `mutates: true` among the orchestrator's granted ones; a case in orchestrator.test.ts compares them, as the area order forbids importing the actions

Facts:
- A changed wording of `agentText.ts` or of the `reply` result in harness-bridge empties the list without an error; the case in views/wave-answers.test.ts takes both texts from the real pools
- A turn cut short is given its messages again, so pool questions are listed once per id
- A question that only a waiting task shows is matched to the listed ones by task and text, as the task's view holds no message id
- Waves of an earlier release had one turn per question, named by its launch; those questions are listed from there
- The running turn is the latest launch's while the turn lock is held, which also holds before its prompt reaches the session file
- A user message starts a new turn; entries before the first one are dropped
- A tasks.message call may name the task by key, by id, or by a prefix of the id
- One wake-up can hold several turns: a refused closing, a notice or a rate limit gives the session another user message

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`orchestratorHome`](#interface-orchestratorHome) | function | ×5 | ×11 | The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's… | `packages/agent-factory/src/wave/orchestrator-session.ts:39-41` |
| [`WaveOrchestrator`](#interface-WaveOrchestrator) | type | ×3 | ×6 | A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions… | `packages/agent-factory/src/wave/orchestrator-session.ts:206` |
| [`isWavesAddCall`](#interface-isWavesAddCall) | constant | ×3 | ×3 | An orchestrator's `factory` call adding tasks to its wave (`waves.add`). | `packages/agent-factory/src/wave/orchestrator-session.ts:46` |
| [`isActingCall`](#interface-isActingCall) | function | ×2 | ×2 | Whether `call` changed or told something; a refused one did not. | `packages/agent-factory/src/wave/orchestrator-session.ts:54-59` |
| [`turnsTime`](#interface-turnsTime) | function | ×2 | ×2 |  | `packages/agent-factory/src/wave/orchestrator-session.ts:225-227` |
| [`ORCHESTRATOR_TURN_LOCK`](#interface-ORCHESTRATOR_TURN_LOCK) | constant | ×1 | ×1 | In the orchestrator's directory: held while a turn runs, so views know one does. | `packages/agent-factory/src/wave/orchestrator-session.ts:37` |
| [`readWaveOrchestrator`](#interface-readWaveOrchestrator) | function | ×1 | ×1 | The orchestrator of `wave`, null before its first turn; `events`: the wave's log, `waveRecords`: its agent records,… | `packages/agent-factory/src/wave/orchestrator-session.ts:209-223` |
| [`turnsSince`](#interface-turnsSince) | function | ×1 | ×1 | The turns of `session` that began at `since` (ISO) or later; none when its thread cannot be read. One wake-up holds… | `packages/agent-factory/src/wave/orchestrator-session.ts:128-131` |
| [`usageOutsideSince`](#interface-usageOutsideSince) | function | ×1 | ×1 | The usage of what the thread of `session` was asked outside its conversation from `since` (ISO) on, null when none is… | `packages/agent-factory/src/wave/orchestrator-session.ts:134-138` |

<a id="interface-orchestratorHome"></a>

**`orchestratorHome`** · `packages/agent-factory/src/wave/orchestrator-session.ts:39-41` · function · ×5 files · ×11 uses

```ts
export function orchestratorHome(waveId: string): { dir: string; sessionId: string }
```

The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's reviews; the id holds the wave, so `findSession` finds this wave's session.

<a id="interface-WaveOrchestrator"></a>

**`WaveOrchestrator`** · `packages/agent-factory/src/wave/orchestrator-session.ts:206` · type · ×3 files · ×6 uses

```ts
export type WaveOrchestrator
```

A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions of
the wave's coders, its last recorded launch. Subjects come from the turns recorded by the wave's launches.

<a id="interface-isWavesAddCall"></a>

**`isWavesAddCall`** · `packages/agent-factory/src/wave/orchestrator-session.ts:46` · constant · ×3 files · ×3 uses

```ts
export const isWavesAddCall
```

An orchestrator's `factory` call adding tasks to its wave (`waves.add`).

<a id="interface-isActingCall"></a>

**`isActingCall`** · `packages/agent-factory/src/wave/orchestrator-session.ts:54-59` · function · ×2 files · ×2 uses

```ts
export function isActingCall({ name, arguments: { action }, isRefused }: OrchestratorCall): boolean
```

Whether `call` changed or told something; a refused one did not.

<a id="interface-turnsTime"></a>

**`turnsTime`** · `packages/agent-factory/src/wave/orchestrator-session.ts:225-227` · function · ×2 files · ×2 uses

```ts
export function turnsTime(turns: readonly Pick<SessionTurn, "began" | "last">[]): number
```

<a id="interface-ORCHESTRATOR_TURN_LOCK"></a>

**`ORCHESTRATOR_TURN_LOCK`** · `packages/agent-factory/src/wave/orchestrator-session.ts:37` · constant · ×1 files · ×1 uses

```ts
export const ORCHESTRATOR_TURN_LOCK
```

In the orchestrator's directory: held while a turn runs, so views know one does.

<a id="interface-readWaveOrchestrator"></a>

**`readWaveOrchestrator`** · `packages/agent-factory/src/wave/orchestrator-session.ts:209-223` · function · ×1 files · ×1 uses

```ts
export async function readWaveOrchestrator(wave: WaveDeclaration, events: WaveEvent[], waveRecords: readonly AgentRecord[], views: ReadonlyMap<string, TaskView>): Promise<WaveOrchestrator | null>
```

The orchestrator of `wave`, null before its first turn; `events`: the wave's log, `waveRecords`: its agent records, `views`: its started tasks by key.

<a id="interface-turnsSince"></a>

**`turnsSince`** · `packages/agent-factory/src/wave/orchestrator-session.ts:128-131` · function · ×1 files · ×1 uses

```ts
export async function turnsSince(session: AgentSession, since: string): Promise<SessionTurn[]>
```

The turns of `session` that began at `since` (ISO) or later; none when its thread cannot be read. One wake-up holds
several when a refused closing, a notice or a rate limit gave it another prompt.

<a id="interface-usageOutsideSince"></a>

**`usageOutsideSince`** · `packages/agent-factory/src/wave/orchestrator-session.ts:134-138` · function · ×1 files · ×1 uses

```ts
export async function usageOutsideSince(session: AgentSession, since: string): Promise<Usage | null>
```

The usage of what the thread of `session` was asked outside its conversation from `since` (ISO) on, null when none is known.
