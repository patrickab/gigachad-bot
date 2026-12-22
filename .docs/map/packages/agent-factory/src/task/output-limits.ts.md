# `packages/agent-factory/src/task/output-limits.ts`

Output limits of a task's agent (coder, documenter), counted over its Pi session branch, without Pi or I/O.

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/reviewer-tool.ts`](../pi/reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OUTPUT_LIMIT_REASON`](#interface-OUTPUT_LIMIT_REASON) | constant | ×4 | ×4 | The reason a task rests `blocked` with after its stop. | `packages/agent-factory/src/task/output-limits.ts:17` |
| [`OUTPUT_STOP_REFUSAL`](#interface-OUTPUT_STOP_REFUSAL) | constant | ×2 | ×2 | Why a tool call after the stop is refused. | `packages/agent-factory/src/task/output-limits.ts:19` |
| [`SessionEntry`](#interface-SessionEntry) | type | ×2 | ×4 |  | `packages/agent-factory/src/task/output-limits.ts:25` |
| [`isOutputStopped`](#interface-isOutputStopped) | function | ×2 | ×4 | Whether the stop was told in the current round: the agent's tool calls are refused and its round ends blocked. | `packages/agent-factory/src/task/output-limits.ts:62-64` |
| [`tellingDraft`](#interface-tellingDraft) | function | ×2 | ×2 | The message that tells the agent, a user-role `custom_message` draft. | `packages/agent-factory/src/task/output-limits.ts:85-91` |
| [`callsTool`](#interface-callsTool) | function | ×1 | ×1 | Whether the entry is an assistant message calling one of `tools`. | `packages/agent-factory/src/task/output-limits.ts:40-43` |
| [`dueTelling`](#interface-dueTelling) | function | ×1 | ×1 | The telling due now under the task's settings, null when none; a limit absent or 0 never fires. | `packages/agent-factory/src/task/output-limits.ts:74-82` |
| [`isStopDue`](#interface-isStopDue) | function | ×1 | ×1 | Whether the round's output, `entries` plus an active run's `runOutputTokens`, reached an untold stop under `settings`. | `packages/agent-factory/src/task/output-limits.ts:67-71` |
| [`outputSpan`](#interface-outputSpan) | function | ×1 | ×1 | The output tokens after the last entry `opensSpan` holds for, and whether a `toldType` message came after it. | `packages/agent-factory/src/task/output-limits.ts:48-56` |
| [`OUTPUT_REPORT_TYPE`](#interface-OUTPUT_REPORT_TYPE) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/output-limits.ts:20` |
| [`OUTPUT_STOP_TYPE`](#interface-OUTPUT_STOP_TYPE) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/output-limits.ts:21` |
| [`OutputSpan`](#interface-OutputSpan) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/output-limits.ts:26` |
| [`OutputTelling`](#interface-OutputTelling) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/output-limits.ts:27` |

<a id="interface-OUTPUT_LIMIT_REASON"></a>

**`OUTPUT_LIMIT_REASON`** · `packages/agent-factory/src/task/output-limits.ts:17` · constant · ×4 files · ×4 uses

```ts
export const OUTPUT_LIMIT_REASON
```

The reason a task rests `blocked` with after its stop.

<a id="interface-OUTPUT_STOP_REFUSAL"></a>

**`OUTPUT_STOP_REFUSAL`** · `packages/agent-factory/src/task/output-limits.ts:19` · constant · ×2 files · ×2 uses

```ts
export const OUTPUT_STOP_REFUSAL
```

Why a tool call after the stop is refused.

<a id="interface-SessionEntry"></a>

**`SessionEntry`** · `packages/agent-factory/src/task/output-limits.ts:25` · type · ×2 files · ×4 uses

```ts
export type SessionEntry
```

<a id="interface-isOutputStopped"></a>

**`isOutputStopped`** · `packages/agent-factory/src/task/output-limits.ts:62-64` · function · ×2 files · ×4 uses

```ts
export function isOutputStopped(entries: Iterable<SessionEntry>): boolean
```

Whether the stop was told in the current round: the agent's tool calls are refused and its round ends blocked.

<a id="interface-tellingDraft"></a>

**`tellingDraft`** · `packages/agent-factory/src/task/output-limits.ts:85-91` · function · ×2 files · ×2 uses

```ts
export function tellingDraft(telling: OutputTelling, settings: Settings)
```

The message that tells the agent, a user-role `custom_message` draft.

<a id="interface-callsTool"></a>

**`callsTool`** · `packages/agent-factory/src/task/output-limits.ts:40-43` · function · ×1 files · ×1 uses

```ts
export function callsTool(entry: SessionEntry, tools: readonly string[]): boolean
```

Whether the entry is an assistant message calling one of `tools`.

<a id="interface-dueTelling"></a>

**`dueTelling`** · `packages/agent-factory/src/task/output-limits.ts:74-82` · function · ×1 files · ×1 uses

```ts
export function dueTelling(entries: readonly SessionEntry[], settings: Settings): OutputTelling | null
```

The telling due now under the task's settings, null when none; a limit absent or 0 never fires.

<a id="interface-isStopDue"></a>

**`isStopDue`** · `packages/agent-factory/src/task/output-limits.ts:67-71` · function · ×1 files · ×1 uses

```ts
export function isStopDue(entries: Iterable<SessionEntry>, runOutputTokens: number, settings: Settings): boolean
```

Whether the round's output, `entries` plus an active run's `runOutputTokens`, reached an untold stop under `settings`.

<a id="interface-outputSpan"></a>

**`outputSpan`** · `packages/agent-factory/src/task/output-limits.ts:48-56` · function · ×1 files · ×1 uses

```ts
export function outputSpan(entries: Iterable<SessionEntry>, opensSpan: (entry: SessionEntry) => boolean, toldType: string): OutputSpan
```

The output tokens after the last entry `opensSpan` holds for, and whether a `toldType` message came after it.

<a id="interface-OUTPUT_REPORT_TYPE"></a>

**`OUTPUT_REPORT_TYPE`** · `packages/agent-factory/src/task/output-limits.ts:20` · constant · ×0 files · ×0 uses

```ts
export const OUTPUT_REPORT_TYPE
```

<a id="interface-OUTPUT_STOP_TYPE"></a>

**`OUTPUT_STOP_TYPE`** · `packages/agent-factory/src/task/output-limits.ts:21` · constant · ×0 files · ×0 uses

```ts
export const OUTPUT_STOP_TYPE
```

<a id="interface-OutputSpan"></a>

**`OutputSpan`** · `packages/agent-factory/src/task/output-limits.ts:26` · type · ×0 files · ×0 uses

```ts
export type OutputSpan
```

<a id="interface-OutputTelling"></a>

**`OutputTelling`** · `packages/agent-factory/src/task/output-limits.ts:27` · type · ×0 files · ×0 uses

```ts
export type OutputTelling
```
