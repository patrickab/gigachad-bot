# `packages/agent-factory/src/task/output-limits.ts`

Decides when an agent has written too much output: a task's agent must report or stop, an orchestrator is reminded.

Counts the output tokens in a coder's or documenter's session against two limits of the task's settings: the softer asks for a report to the coder's partner (the wave's orchestrator, else the supervisor), the harder ends the round `blocked` after a last hand-over with `coder_done` (a text for an agent without that tool). Pi and thread coders share it, including the decision of what an agent is told between two steps. The wave orchestrator's notice, which only reminds it to submit or ask, has its rule here for both ways too.

Consumes:
- Session entries in Pi's shape: assistant messages with `usage.output`, `factory-round` entries and the limit messages told earlier
- `outputReportTokens` and `outputStopTokens` of the task's settings
- The name of the `coder_done` contract, which the stop message and refusal ask for

Provides:
- Which limit message is due, and its text
- The messages due at a step boundary: the worktree sync the host hands in, then the limit's
- Whether the current round is stopped, which makes the hosts refuse tool calls other than `coder_done`
- The text that refuses a call after the stop; it and the stop message ask for text where the agent lacks the tool (a thread of an older release)
- The orchestrator's notice, due once per 40,000 output tokens since its last prompt or call that returns a result
- An entry for one step of a thread's run, so thread hosts count as Pi's entries do

Invariants:
- Counts derive from the entries handed in, so a restarted runner continues the same count
- Each message is told once per span: a new round, and for the report also a file change or a report (an `ask` of `factory_message`, or the retired ask tool), opens a new span
- After the stop was told nothing further fires in that round, and no sync is asked for

Facts:
- A thread's hook does not see `grep`, `find` and `ls`, so they are not refused after the stop
- A step's `factory_message` call handed in without its arguments counts as no report, since an `ask` cannot be told from a `send`
- A limit that is absent or 0 never fires
- The message that contains the span-opening call is not counted itself
- A report is asked only of an agent that goes on; the stop always gets its one turn to hand over
- The retired report tool's name and the orchestrator's result tools are repeated here as literals: renaming one elsewhere breaks the span silently

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OUTPUT_LIMIT_REASON`](#interface-OUTPUT_LIMIT_REASON) | constant | ×4 | ×4 | The reason a task rests `blocked` with after its stop. | `packages/agent-factory/src/task/output-limits.ts:22` |
| [`SessionEntry`](#interface-SessionEntry) | type | ×2 | ×6 |  | `packages/agent-factory/src/task/output-limits.ts:38` |
| [`boundaryDrafts`](#interface-boundaryDrafts) | function | ×2 | ×2 | The messages due at a step boundary of a running agent. `goesOn`: another model request follows anyway. A report is… | `packages/agent-factory/src/task/output-limits.ts:129-136` |
| [`isOutputStopped`](#interface-isOutputStopped) | function | ×2 | ×7 | Whether the stop was told in the current round: the agent's tool calls are refused and its round ends blocked. | `packages/agent-factory/src/task/output-limits.ts:98-100` |
| [`outputStopRefusal`](#interface-outputStopRefusal) | constant | ×2 | ×2 | Why a tool call after the stop is refused. | `packages/agent-factory/src/task/output-limits.ts:26-27` |
| [`stepEntry`](#interface-stepEntry) | function | ×2 | ×3 | An assistant message of one step of a thread's run, as the spans count it. | `packages/agent-factory/src/task/output-limits.ts:77-80` |
| [`ORCHESTRATOR_NOTICE_TYPE`](#interface-ORCHESTRATOR_NOTICE_TYPE) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/output-limits.ts:34` |
| [`OUTPUT_STOP_TYPE`](#interface-OUTPUT_STOP_TYPE) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/output-limits.ts:29` |
| [`dueOrchestratorNotice`](#interface-dueOrchestratorNotice) | function | ×1 | ×1 | The notice an orchestrator is told before its next model request, null when none is due. | `packages/agent-factory/src/task/output-limits.ts:87-91` |
| [`ORCHESTRATOR_NOTICE_TOKENS`](#interface-ORCHESTRATOR_NOTICE_TOKENS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/output-limits.ts:33` |
| [`OUTPUT_REPORT_TYPE`](#interface-OUTPUT_REPORT_TYPE) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/output-limits.ts:28` |
| [`OutputSpan`](#interface-OutputSpan) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/output-limits.ts:39` |
| [`OutputTelling`](#interface-OutputTelling) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/output-limits.ts:40` |
| [`StepCall`](#interface-StepCall) | type | ×0 | ×0 | A tool call of a step: its bare name, with its arguments where the caller knows them. | `packages/agent-factory/src/task/output-limits.ts:74` |
| [`callsTool`](#interface-callsTool) | constant | ×0 | ×0 | Whether the entry is an assistant message calling one of `tools`. | `packages/agent-factory/src/task/output-limits.ts:58` |
| [`dueTelling`](#interface-dueTelling) | function | ×0 | ×0 | The telling due now under the task's settings, null when none; a limit absent or 0 never fires. | `packages/agent-factory/src/task/output-limits.ts:103-111` |
| [`outputSpan`](#interface-outputSpan) | function | ×0 | ×0 | The output tokens after the last entry `opensSpan` holds for, and whether a `toldType` message came after it. | `packages/agent-factory/src/task/output-limits.ts:63-71` |
| [`tellingDraft`](#interface-tellingDraft) | function | ×0 | ×0 | The message that tells the agent, a user-role `custom_message` draft. | `packages/agent-factory/src/task/output-limits.ts:114-123` |

<a id="interface-OUTPUT_LIMIT_REASON"></a>

**`OUTPUT_LIMIT_REASON`** · `packages/agent-factory/src/task/output-limits.ts:22` · constant · ×4 files · ×4 uses

```ts
export const OUTPUT_LIMIT_REASON
```

The reason a task rests `blocked` with after its stop.

<a id="interface-SessionEntry"></a>

**`SessionEntry`** · `packages/agent-factory/src/task/output-limits.ts:38` · type · ×2 files · ×6 uses

```ts
export type SessionEntry
```

<a id="interface-boundaryDrafts"></a>

**`boundaryDrafts`** · `packages/agent-factory/src/task/output-limits.ts:129-136` · function · ×2 files · ×2 uses

```ts
export async function boundaryDrafts<SyncDraft>(entries: readonly SessionEntry[], settings: Settings, { goesOn, hasHandOverTool }: { goesOn: boolean; hasHandOverTool: boolean }, sync: () => Promise<SyncDraft | undefined>)
```

The messages due at a step boundary of a running agent. `goesOn`: another model request follows anyway. A report is
asked only of an agent that goes on; the stop always gets its one turn to hand over.

<a id="interface-isOutputStopped"></a>

**`isOutputStopped`** · `packages/agent-factory/src/task/output-limits.ts:98-100` · function · ×2 files · ×7 uses

```ts
export function isOutputStopped(entries: Iterable<SessionEntry>): boolean
```

Whether the stop was told in the current round: the agent's tool calls are refused and its round ends blocked.

<a id="interface-outputStopRefusal"></a>

**`outputStopRefusal`** · `packages/agent-factory/src/task/output-limits.ts:26-27` · constant · ×2 files · ×2 uses

```ts
export const outputStopRefusal
```

Why a tool call after the stop is refused.

<a id="interface-stepEntry"></a>

**`stepEntry`** · `packages/agent-factory/src/task/output-limits.ts:77-80` · function · ×2 files · ×3 uses

```ts
export function stepEntry(calls: readonly StepCall[], outputTokenCount: number): SessionEntry
```

An assistant message of one step of a thread's run, as the spans count it.

<a id="interface-ORCHESTRATOR_NOTICE_TYPE"></a>

**`ORCHESTRATOR_NOTICE_TYPE`** · `packages/agent-factory/src/task/output-limits.ts:34` · constant · ×1 files · ×1 uses

```ts
export const ORCHESTRATOR_NOTICE_TYPE
```

<a id="interface-OUTPUT_STOP_TYPE"></a>

**`OUTPUT_STOP_TYPE`** · `packages/agent-factory/src/task/output-limits.ts:29` · constant · ×1 files · ×1 uses

```ts
export const OUTPUT_STOP_TYPE
```

<a id="interface-dueOrchestratorNotice"></a>

**`dueOrchestratorNotice`** · `packages/agent-factory/src/task/output-limits.ts:87-91` · function · ×1 files · ×1 uses

```ts
export function dueOrchestratorNotice(entries: Iterable<SessionEntry>): string | null
```

The notice an orchestrator is told before its next model request, null when none is due.

<a id="interface-ORCHESTRATOR_NOTICE_TOKENS"></a>

**`ORCHESTRATOR_NOTICE_TOKENS`** · `packages/agent-factory/src/task/output-limits.ts:33` · constant · ×0 files · ×0 uses

```ts
export const ORCHESTRATOR_NOTICE_TOKENS
```

<a id="interface-OUTPUT_REPORT_TYPE"></a>

**`OUTPUT_REPORT_TYPE`** · `packages/agent-factory/src/task/output-limits.ts:28` · constant · ×0 files · ×0 uses

```ts
export const OUTPUT_REPORT_TYPE
```

<a id="interface-OutputSpan"></a>

**`OutputSpan`** · `packages/agent-factory/src/task/output-limits.ts:39` · type · ×0 files · ×0 uses

```ts
export type OutputSpan
```

<a id="interface-OutputTelling"></a>

**`OutputTelling`** · `packages/agent-factory/src/task/output-limits.ts:40` · type · ×0 files · ×0 uses

```ts
export type OutputTelling
```

<a id="interface-StepCall"></a>

**`StepCall`** · `packages/agent-factory/src/task/output-limits.ts:74` · type · ×0 files · ×0 uses

```ts
export type StepCall
```

A tool call of a step: its bare name, with its arguments where the caller knows them.

<a id="interface-callsTool"></a>

**`callsTool`** · `packages/agent-factory/src/task/output-limits.ts:58` · constant · ×0 files · ×0 uses

```ts
export const callsTool
```

Whether the entry is an assistant message calling one of `tools`.

<a id="interface-dueTelling"></a>

**`dueTelling`** · `packages/agent-factory/src/task/output-limits.ts:103-111` · function · ×0 files · ×0 uses

```ts
export function dueTelling(entries: readonly SessionEntry[], settings: Settings): OutputTelling | null
```

The telling due now under the task's settings, null when none; a limit absent or 0 never fires.

<a id="interface-outputSpan"></a>

**`outputSpan`** · `packages/agent-factory/src/task/output-limits.ts:63-71` · function · ×0 files · ×0 uses

```ts
export function outputSpan(entries: Iterable<SessionEntry>, opensSpan: (entry: SessionEntry) => boolean, toldType: string): OutputSpan
```

The output tokens after the last entry `opensSpan` holds for, and whether a `toldType` message came after it.

<a id="interface-tellingDraft"></a>

**`tellingDraft`** · `packages/agent-factory/src/task/output-limits.ts:114-123` · function · ×0 files · ×0 uses

```ts
export function tellingDraft(telling: OutputTelling, settings: Settings, hasHandOverTool: boolean)
```

The message that tells the agent, a user-role `custom_message` draft.
