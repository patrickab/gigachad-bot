# `packages/agent-factory/src/pi/tool.ts`

How agents' factory tool calls and the Pi modules run factory actions: each in a fresh CLI process, free of Pi

Agents look up and steer factory work through one tool that takes an action name. Every action runs in a new child process of the factory's CLI, from the release the session loaded. The tool's registration in Pi, the tool table of engine threads and the other modules of this directory all make their calls through here.

Consumes:
- The CLI of the factory root this module was loaded from; action calls run through the one spawn in base/release-call.ts, the schema reads through a blocking spawn of this module
- The current agent's values, for the caller's role and the child's environment

Provides:
- The `factory` tool's call, whose failures carry the agent's line
- Typed calls of core actions for the plugin's own modules, which throw the core's error
- The card and text of an action's result, as the session's own release renders them
- The caller's role: the assigned one, else coder in a session holding a task, else supervisor
- The end of each factory tool call made in this process, failed ones too, announced with its session to whoever subscribed

Invariants:
- It loads no value of a Pi library, directly or through its imports: each tool call of an engine thread and each task runner loads this module, and Pi's libraries would cost each of them about 50 MB and 0.3 s
- The modules of this directory run core actions through the CLI child; the brainstorm tool's start of an approved plan, the work of `plans.start`, runs in the session's own process when that runs the current release
- A call never follows a promotion to another release; only a starting action goes on into the release its start runs on, inside the child

State:
- The subscribers to the ends of calls, in memory of the process

Facts:
- In a checkout the action calls run the code as it is on disk
- A plugin call without an origin clears the session id in the child, which would otherwise take this session for the origin
- A plugin call skips the role check that a tool call gets
- An abort interrupts the child with SIGINT

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](../views/agent-view.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/defaults-command.ts`](defaults-command.ts.md)
- [`packages/agent-factory/src/pi/factory-agent.ts`](factory-agent.ts.md)
- [`packages/agent-factory/src/pi/feedback-tool.ts`](feedback-tool.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](notifier.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](task-detail-tui.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolError`](#interface-toolError) | constant | ×8 | ×16 |  | `packages/agent-factory/src/pi/tool.ts:30` |
| [`toolText`](#interface-toolText) | constant | ×7 | ×19 | A Pi tool's text result, and its error form. | `packages/agent-factory/src/pi/tool.ts:29` |
| [`factoryCall`](#interface-factoryCall) | function | ×4 | ×13 | Runs one core action in the own CLI (`--call`); throws the core's `FactoryError`. | `packages/agent-factory/src/pi/tool.ts:87-91` |
| [`FACTORY_TOOL_NAME`](#interface-FACTORY_TOOL_NAME) | constant | ×3 | ×7 |  | `packages/agent-factory/src/pi/tool.ts:32` |
| [`callFactoryToolChild`](#interface-callFactoryToolChild) | function | ×3 | ×4 | Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot… | `packages/agent-factory/src/pi/tool.ts:58-68` |
| [`cliJsonSync`](#interface-cliJsonSync) | function | ×3 | ×4 | Runs the own CLI with `args` once and answers the JSON it prints: the registration-time reads of the actions' specs. | `packages/agent-factory/src/pi/tool.ts:78-84` |
| [`toolFailureLine`](#interface-toolFailureLine) | constant | ×3 | ×5 | The agent's line for a failure of a factory tool call. | `packages/agent-factory/src/pi/tool.ts:40` |
| [`factoryView`](#interface-factoryView) | function | ×2 | ×2 | The card and the agent's text of `action`'s `result`, rendered by the own CLI (`--view`); throws as… | `packages/agent-factory/src/pi/tool.ts:71-75` |
| [`isTaskSession`](#interface-isTaskSession) | function | ×2 | ×3 | Whether the tool runs in a factory task's session: Pi started by the runner, or a session branch holding a… | `packages/agent-factory/src/pi/tool.ts:94-98` |
| [`announceFactoryCallEnd`](#interface-announceFactoryCallEnd) | function | ×1 | ×1 | Tells the listeners that a factory tool call of the session `origin` ended. | `packages/agent-factory/src/pi/tool.ts:51-53` |
| [`onFactoryCallEnd`](#interface-onFactoryCallEnd) | function | ×1 | ×1 | Calls `listener` with the session of every factory tool call that ends in this process, failed ones too; answers how to… | `packages/agent-factory/src/pi/tool.ts:45-48` |
| [`toolRole`](#interface-toolRole) | function | ×1 | ×2 | The caller's role: the assigned one in a factory pi, else coder in a session holding a task, else the supervisor. | `packages/agent-factory/src/pi/tool.ts:101-105` |
| [`FactoryToolCall`](#interface-FactoryToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/tool.ts:55` |

<a id="interface-toolError"></a>

**`toolError`** · `packages/agent-factory/src/pi/tool.ts:30` · constant · ×8 files · ×16 uses

```ts
export const toolError
```

<a id="interface-toolText"></a>

**`toolText`** · `packages/agent-factory/src/pi/tool.ts:29` · constant · ×7 files · ×19 uses

```ts
export const toolText
```

A Pi tool's text result, and its error form.

<a id="interface-factoryCall"></a>

**`factoryCall`** · `packages/agent-factory/src/pi/tool.ts:87-91` · function · ×4 files · ×13 uses

```ts
export async function factoryCall<N extends ActionName>(action: N, params: Record<string, unknown>, options: { cwd: string; origin?: string; signal?: AbortSignal }): Promise<ActionResult<N>>
```

Runs one core action in the own CLI (`--call`); throws the core's `FactoryError`.

<a id="interface-FACTORY_TOOL_NAME"></a>

**`FACTORY_TOOL_NAME`** · `packages/agent-factory/src/pi/tool.ts:32` · constant · ×3 files · ×7 uses

```ts
export const FACTORY_TOOL_NAME
```

<a id="interface-callFactoryToolChild"></a>

**`callFactoryToolChild`** · `packages/agent-factory/src/pi/tool.ts:58-68` · function · ×3 files · ×4 uses

```ts
export async function callFactoryToolChild(call: FactoryToolCall): Promise<{ text: string; result: unknown; card: FactoryCard }>
```

Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot run a `FactoryError`.

<a id="interface-cliJsonSync"></a>

**`cliJsonSync`** · `packages/agent-factory/src/pi/tool.ts:78-84` · function · ×3 files · ×4 uses

```ts
export function cliJsonSync<Answer extends object>(args: string[], env: Record<string, string | undefined>): Answer
```

Runs the own CLI with `args` once and answers the JSON it prints: the registration-time reads of the actions' specs.

<a id="interface-toolFailureLine"></a>

**`toolFailureLine`** · `packages/agent-factory/src/pi/tool.ts:40` · constant · ×3 files · ×5 uses

```ts
export const toolFailureLine
```

The agent's line for a failure of a factory tool call.

<a id="interface-factoryView"></a>

**`factoryView`** · `packages/agent-factory/src/pi/tool.ts:71-75` · function · ×2 files · ×2 uses

```ts
export async function factoryView(action: string, params: unknown, result: unknown, cwd: string): Promise<{ card: FactoryCard; text: string }>
```

The card and the agent's text of `action`'s `result`, rendered by the own CLI (`--view`); throws as `callFactoryToolChild`.

<a id="interface-isTaskSession"></a>

**`isTaskSession`** · `packages/agent-factory/src/pi/tool.ts:94-98` · function · ×2 files · ×3 uses

```ts
export function isTaskSession(branch: Iterable<{ type: string }>): boolean
```

Whether the tool runs in a factory task's session: Pi started by the runner, or a session branch holding a `factory-task` entry.

<a id="interface-announceFactoryCallEnd"></a>

**`announceFactoryCallEnd`** · `packages/agent-factory/src/pi/tool.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function announceFactoryCallEnd(origin: string): void
```

Tells the listeners that a factory tool call of the session `origin` ended.

<a id="interface-onFactoryCallEnd"></a>

**`onFactoryCallEnd`** · `packages/agent-factory/src/pi/tool.ts:45-48` · function · ×1 files · ×1 uses

```ts
export function onFactoryCallEnd(listener: (origin: string) => void): () => void
```

Calls `listener` with the session of every factory tool call that ends in this process, failed ones too; answers how to stop it.

<a id="interface-toolRole"></a>

**`toolRole`** · `packages/agent-factory/src/pi/tool.ts:101-105` · function · ×1 files · ×2 uses

```ts
export function toolRole(branch: Iterable<{ type: string }>): ToolRole
```

The caller's role: the assigned one in a factory pi, else coder in a session holding a task, else the supervisor.

<a id="interface-FactoryToolCall"></a>

**`FactoryToolCall`** · `packages/agent-factory/src/pi/tool.ts:55` · type · ×0 files · ×0 uses

```ts
export type FactoryToolCall
```
