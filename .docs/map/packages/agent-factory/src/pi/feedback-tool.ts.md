# `packages/agent-factory/src/pi/feedback-tool.ts`

Offers a task's Pi session the tool that reports what cost an agent time or context.

The tool itself is defined with the feedback records; this registers it in Pi for the task's side of the extension.

Consumes:
- The feedback specification and recorder
- From its caller: the role and which task, wave and plan the session belongs to

Provides:
- The `feedback` tool in Pi, whose result details hold the entry

Facts:
- The entry kept in the result's details survives in the session when there is no plan store

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](../plan/feedback.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerFeedbackTool`](#interface-registerFeedbackTool) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/feedback-tool.ts:14-22` |
| [`FeedbackToolGate`](#interface-FeedbackToolGate) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/feedback-tool.ts:9-12` |

<a id="interface-registerFeedbackTool"></a>

**`registerFeedbackTool`** · `packages/agent-factory/src/pi/feedback-tool.ts:14-22` · function · ×1 files · ×1 uses

```ts
export function registerFeedbackTool(pi: ExtensionAPI, gate: FeedbackToolGate): void
```

<a id="interface-FeedbackToolGate"></a>

**`FeedbackToolGate`** · `packages/agent-factory/src/pi/feedback-tool.ts:9-12` · interface · ×0 files · ×0 uses

```ts
export interface FeedbackToolGate
```
