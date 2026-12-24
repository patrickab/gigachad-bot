# `packages/agent-factory/src/pi/feedback-tool.ts`

The tool with which factory agents report problems that cost them time or context

Agents notice waste in the factory's work, such as needless reading, waiting or guessing. This tool lets them report it when it happens without interrupting their work, and files the report with the plan they work for.

Consumes:
- From its caller: the role and which task, wave and plan the session belongs to

Provides:
- A stored feedback entry in the plan's feedback log, when the session works for a plan; the call returns at once and wakes nobody
- A Pi-free specification and recorder, from which the thread version of the tool is built

Invariants:
- A session that holds neither task nor wave is refused

Facts:
- In Pi the entry is also kept in the tool result's details, so it survives in the session when there is no plan store; the thread version answers only text, so there an entry without a plan is stored nowhere

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](../plan/feedback.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerFeedbackTool`](#interface-registerFeedbackTool) | function | ×2 | ×3 |  | `packages/agent-factory/src/pi/feedback-tool.ts:64-72` |
| [`FEEDBACK_SPEC`](#interface-FEEDBACK_SPEC) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/feedback-tool.ts:38-45` |
| [`FeedbackContext`](#interface-FeedbackContext) | interface | ×1 | ×1 | Whose feedback it is: null when the session holds neither task nor wave; `task` null for a wave's own. | `packages/agent-factory/src/pi/feedback-tool.ts:19-23` |
| [`FeedbackParams`](#interface-FeedbackParams) | type | ×1 | ×1 |  | `packages/agent-factory/src/pi/feedback-tool.ts:36` |
| [`recordFeedback`](#interface-recordFeedback) | function | ×1 | ×2 | Stores `role`'s feedback for `whose`; `entry` is the stored entry, absent on a refusal. | `packages/agent-factory/src/pi/feedback-tool.ts:48-62` |
| [`FEEDBACK_TOOL`](#interface-FEEDBACK_TOOL) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/feedback-tool.ts:16` |
| [`FeedbackToolGate`](#interface-FeedbackToolGate) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/feedback-tool.ts:25-28` |

<a id="interface-registerFeedbackTool"></a>

**`registerFeedbackTool`** · `packages/agent-factory/src/pi/feedback-tool.ts:64-72` · function · ×2 files · ×3 uses

```ts
export function registerFeedbackTool(pi: ExtensionAPI, gate: FeedbackToolGate): void
```

<a id="interface-FEEDBACK_SPEC"></a>

**`FEEDBACK_SPEC`** · `packages/agent-factory/src/pi/feedback-tool.ts:38-45` · constant · ×1 files · ×1 uses

```ts
export const FEEDBACK_SPEC
```

<a id="interface-FeedbackContext"></a>

**`FeedbackContext`** · `packages/agent-factory/src/pi/feedback-tool.ts:19-23` · interface · ×1 files · ×1 uses

```ts
export interface FeedbackContext
```

Whose feedback it is: null when the session holds neither task nor wave; `task` null for a wave's own.

<a id="interface-FeedbackParams"></a>

**`FeedbackParams`** · `packages/agent-factory/src/pi/feedback-tool.ts:36` · type · ×1 files · ×1 uses

```ts
export type FeedbackParams
```

<a id="interface-recordFeedback"></a>

**`recordFeedback`** · `packages/agent-factory/src/pi/feedback-tool.ts:48-62` · function · ×1 files · ×2 uses

```ts
export async function recordFeedback(params: FeedbackParams, role: string, whose: () => Promise<FeedbackContext | null>): Promise<{ text: string; isError: boolean; entry?: FeedbackEntry }>
```

Stores `role`'s feedback for `whose`; `entry` is the stored entry, absent on a refusal.

<a id="interface-FEEDBACK_TOOL"></a>

**`FEEDBACK_TOOL`** · `packages/agent-factory/src/pi/feedback-tool.ts:16` · constant · ×0 files · ×0 uses

```ts
export const FEEDBACK_TOOL
```

<a id="interface-FeedbackToolGate"></a>

**`FeedbackToolGate`** · `packages/agent-factory/src/pi/feedback-tool.ts:25-28` · interface · ×0 files · ×0 uses

```ts
export interface FeedbackToolGate
```
