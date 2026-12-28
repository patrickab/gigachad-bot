# `packages/agent-factory/src/agents/session-figures.ts`

Counts what an agent's session used and did: tokens, turns, tool calls, failures, and where its time and rounds went.

The table kept for a finished wave shows how each agent spent its effort; this module derives those numbers from the session's entries, without any I/O. It also decides which failed tool results are real failures and which are only a command's normal outcome or a probe.

Consumes:
- Session entries in Pi's shape, with the model-call definition of the metrics module
- A task session's factory-round and factory-state entries, which cut it into rounds
- The name of the tool that starts a subagent

Provides:
- The figures of one agent, and the sum over several
- The time in model calls and in tool calls, and per round its start, end and cost
- The one list of tools that change files, and the one test for an `ask` of `factory_message`
- The one rule for telling a failed tool call from a command that exited non-zero and from a probe
- How much output an agent produced before its first file change

Invariants:
- Token totals and peak context include cache-warming entries; turns count assistant messages only
- Waiting covers subagent calls until their result and an agent's questions (an `ask` of `factory_message`, or `ask_supervisor`) until the next user message, never the model; a task's session, known by its `factory-task` entry, counts no question
- A subagent call is a call of `spawn_subagent`, or of `scout` in sessions that have that tool: dropping the second name loses their waiting time
- A probe is counted apart and never as a failed call
- Tool calls that run side by side count their time once
- It does no I/O and imports at run time only light modules, so detached runners may load it

Facts:
- A shell command's exit is recognised by a line in Pi's result text, `Command exited with code N`: a changed wording there, or an error text cut before that line, breaks the classification
- A model call is timed from its message's own start stamp to its entry's time; a message that carries no earlier start (a thread's answer no model request tells of) is timed from the message before it
- A tool call whose turn was cut off never gets a result: the next task state entry closes it and its time is not counted
- An errored assistant message without usage is a thread's failed turn: the cost of its round is unknown
- Exit codes 126 and 127 mean the command could not run and count as failures
- Token counts of tool arguments and results are estimates from characters; plain text output is what remains after reasoning and the estimated tool arguments, floored at zero
- A coder's question is left out of waiting: one that pauses the task is counted by the task's own waiting state, one with a default holds nothing up

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](metrics.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](subagents.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](message-host.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](tool-failures.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](tool-server-runner.ts.md)
- [`packages/agent-factory/src/pi/pool-tool.ts`](../pi/pool-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](../stats/insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](../stats/insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MESSAGE_TOOL_NAME`](#interface-MESSAGE_TOOL_NAME) | constant | ×6 | ×9 | The message pools' tool in the threads of every role. | `packages/agent-factory/src/agents/session-figures.ts:25` |
| [`isProbe`](#interface-isProbe) | function | ×4 | ×4 | Whether a failed result only probed: a bash command that exited 1 printing nothing (a grep without a match, `test`), an… | `packages/agent-factory/src/agents/session-figures.ts:55-62` |
| [`PI_MESSAGE_TOOL_NAME`](#interface-PI_MESSAGE_TOOL_NAME) | constant | ×3 | ×3 | Its name in a user's own Pi, where another extension may hold `intercom` (`pi-intercom`), and in threads that an older… | `packages/agent-factory/src/agents/session-figures.ts:27` |
| [`PI_MESSAGE_TOOL_NOTE`](#interface-PI_MESSAGE_TOOL_NOTE) | constant | ×2 | ×2 | Begins the description of the tool under `PI_MESSAGE_TOOL_NAME`. | `packages/agent-factory/src/agents/session-figures.ts:29` |
| [`isMessageAsk`](#interface-isMessageAsk) | function | ×2 | ×2 | Whether a call is an `ask` of the message tool; false when its arguments are not known. | `packages/agent-factory/src/agents/session-figures.ts:106-108` |
| [`isMessageTool`](#interface-isMessageTool) | constant | ×2 | ×4 | Whether `name`, without a server's prefix, is the message tool under either name. | `packages/agent-factory/src/agents/session-figures.ts:32` |
| [`sumFigures`](#interface-sumFigures) | function | ×2 | ×2 | Several agents' figures as one, `peakContext` the largest; null for none. | `packages/agent-factory/src/agents/session-figures.ts:265-284` |
| [`FILE_CHANGE_TOOLS`](#interface-FILE_CHANGE_TOOLS) | constant | ×1 | ×1 | The tools whose call changes a file. | `packages/agent-factory/src/agents/session-figures.ts:22` |
| [`isCommandExitResult`](#interface-isCommandExitResult) | function | ×1 | ×1 | Whether a failed result is a bash command that ran and exited non-zero: its result, not a failure; 126/127 (not run)… | `packages/agent-factory/src/agents/session-figures.ts:40-44` |
| [`outputBeforeFirstFileChange`](#interface-outputBeforeFirstFileChange) | function | ×1 | ×1 | The output tokens of the model calls before the first call that changes a file (its own excluded); all of them without… | `packages/agent-factory/src/agents/session-figures.ts:252-262` |
| [`sessionFigures`](#interface-sessionFigures) | function | ×1 | ×1 | The figures of one or several sessions' entries, concatenated. | `packages/agent-factory/src/agents/session-figures.ts:89-103` |
| [`sessionRounds`](#interface-sessionRounds) | function | ×1 | ×1 | The rounds of a task's session with their times and the cost of their model calls. | `packages/agent-factory/src/agents/session-figures.ts:183-204` |
| [`sessionTime`](#interface-sessionTime) | function | ×1 | ×1 | The ms the session's agent spent in model calls and in tool calls, parallel calls counted once; both null without a… | `packages/agent-factory/src/agents/session-figures.ts:150-174` |

<a id="interface-MESSAGE_TOOL_NAME"></a>

**`MESSAGE_TOOL_NAME`** · `packages/agent-factory/src/agents/session-figures.ts:25` · constant · ×6 files · ×9 uses

```ts
export const MESSAGE_TOOL_NAME
```

The message pools' tool in the threads of every role.

<a id="interface-isProbe"></a>

**`isProbe`** · `packages/agent-factory/src/agents/session-figures.ts:55-62` · function · ×4 files · ×4 uses

```ts
export function isProbe(toolName: string, text: string): boolean
```

Whether a failed result only probed: a bash command that exited 1 printing nothing (a grep without a match, `test`),
an `ls`/`cat` of a missing path, or a read of a missing file. Its error text must hold the bash exit status line.

<a id="interface-PI_MESSAGE_TOOL_NAME"></a>

**`PI_MESSAGE_TOOL_NAME`** · `packages/agent-factory/src/agents/session-figures.ts:27` · constant · ×3 files · ×3 uses

```ts
export const PI_MESSAGE_TOOL_NAME
```

Its name in a user's own Pi, where another extension may hold `intercom` (`pi-intercom`), and in threads that an older release started.

<a id="interface-PI_MESSAGE_TOOL_NOTE"></a>

**`PI_MESSAGE_TOOL_NOTE`** · `packages/agent-factory/src/agents/session-figures.ts:29` · constant · ×2 files · ×2 uses

```ts
export const PI_MESSAGE_TOOL_NOTE
```

Begins the description of the tool under `PI_MESSAGE_TOOL_NAME`.

<a id="interface-isMessageAsk"></a>

**`isMessageAsk`** · `packages/agent-factory/src/agents/session-figures.ts:106-108` · function · ×2 files · ×2 uses

```ts
export function isMessageAsk(call: Entry): boolean
```

Whether a call is an `ask` of the message tool; false when its arguments are not known.

<a id="interface-isMessageTool"></a>

**`isMessageTool`** · `packages/agent-factory/src/agents/session-figures.ts:32` · constant · ×2 files · ×4 uses

```ts
export const isMessageTool
```

Whether `name`, without a server's prefix, is the message tool under either name.

<a id="interface-sumFigures"></a>

**`sumFigures`** · `packages/agent-factory/src/agents/session-figures.ts:265-284` · function · ×2 files · ×2 uses

```ts
export function sumFigures(figures: readonly SessionFigures[]): SessionFigures | null
```

Several agents' figures as one, `peakContext` the largest; null for none.

<a id="interface-FILE_CHANGE_TOOLS"></a>

**`FILE_CHANGE_TOOLS`** · `packages/agent-factory/src/agents/session-figures.ts:22` · constant · ×1 files · ×1 uses

```ts
export const FILE_CHANGE_TOOLS: readonly string[]
```

The tools whose call changes a file.

<a id="interface-isCommandExitResult"></a>

**`isCommandExitResult`** · `packages/agent-factory/src/agents/session-figures.ts:40-44` · function · ×1 files · ×1 uses

```ts
export function isCommandExitResult(toolName: string, text: string): boolean
```

Whether a failed result is a bash command that ran and exited non-zero: its result, not a failure; 126/127 (not run) are failures.

<a id="interface-outputBeforeFirstFileChange"></a>

**`outputBeforeFirstFileChange`** · `packages/agent-factory/src/agents/session-figures.ts:252-262` · function · ×1 files · ×1 uses

```ts
export function outputBeforeFirstFileChange(entries: readonly Entry[]): number
```

The output tokens of the model calls before the first call that changes a file (its own excluded); all of them without one.

<a id="interface-sessionFigures"></a>

**`sessionFigures`** · `packages/agent-factory/src/agents/session-figures.ts:89-103` · function · ×1 files · ×1 uses

```ts
export function sessionFigures(entries: readonly Entry[]): SessionFigures
```

The figures of one or several sessions' entries, concatenated.

<a id="interface-sessionRounds"></a>

**`sessionRounds`** · `packages/agent-factory/src/agents/session-figures.ts:183-204` · function · ×1 files · ×1 uses

```ts
export function sessionRounds(entries: readonly Entry[]): CoderTime["rounds"]
```

The rounds of a task's session with their times and the cost of their model calls.

<a id="interface-sessionTime"></a>

**`sessionTime`** · `packages/agent-factory/src/agents/session-figures.ts:150-174` · function · ×1 files · ×1 uses

```ts
export function sessionTime(entries: readonly Entry[]): Pick<CoderTime, "modelMs" | "toolsMs">
```

The ms the session's agent spent in model calls and in tool calls, parallel calls counted once; both null without a model call.
