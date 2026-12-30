# `packages/agent-factory/src/actions/factory-call.ts`

Runs the factory tool's calls and other factory actions in a child process of the command line

Agents reach the factory through one `factory` tool, registered in Pi and offered to engine threads; both run each call through here, so a session stays on its own factory release. It also decides which role a caller has and whether a session belongs to a task.

Consumes:
- The factory command line of the release this module was loaded from, run with `bun`
- The agent values: assigned role, task-session flag and session id of a child

Provides:
- One factory tool call with the caller's role, directory and session, answering text, result and card
- Direct action calls (`factoryCall`) without role check or view, and rendering of a result's card
- An in-process signal when a session's factory tool call ends, failed ones too
- The caller's role: the assigned one, else coder in a session holding a task, else supervisor
- The text and error result forms of a Pi tool

Invariants:
- Loads no value of a Pi library and not `cards-tui.ts`: each tool call of an engine thread and each task runner loads it

State:
- The listeners for ended calls, in memory of this process

Facts:
- `factoryCall` without an origin clears the session id in the child's environment, so it does not inherit this session's
- A failed call the child answered already carries the agent's message line and is not reformatted
- The synchronous CLI read used at tool registration fails when `bun` is not on PATH

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](../views/agent-view.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/actions/notifier.ts`](notifier.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/pi/defaults-command.ts`](../pi/defaults-command.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](../pi/index.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](../pi/map-tools.ts.md)
- [`packages/agent-factory/src/pi/pool-tool.ts`](../pi/pool-tool.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](../pi/register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/spawn-subagent-tool.ts`](../pi/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](../pi/task-detail-tui.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolError`](#interface-toolError) | constant | ×7 | ×13 |  | `packages/agent-factory/src/actions/factory-call.ts:28` |
| [`toolText`](#interface-toolText) | constant | ×5 | ×12 | A Pi tool's text result, and its error form. | `packages/agent-factory/src/actions/factory-call.ts:27` |
| [`factoryCall`](#interface-factoryCall) | function | ×4 | ×15 | Runs one core action in the own CLI (`--call`); throws the core's `FactoryError`. | `packages/agent-factory/src/actions/factory-call.ts:85-89` |
| [`callFactoryToolChild`](#interface-callFactoryToolChild) | function | ×3 | ×3 | Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot… | `packages/agent-factory/src/actions/factory-call.ts:56-66` |
| [`toolFailureLine`](#interface-toolFailureLine) | constant | ×3 | ×4 | The agent's line for a failure of a factory tool call. | `packages/agent-factory/src/actions/factory-call.ts:38` |
| [`FACTORY_TOOL_NAME`](#interface-FACTORY_TOOL_NAME) | constant | ×2 | ×3 |  | `packages/agent-factory/src/actions/factory-call.ts:30` |
| [`cliJsonSync`](#interface-cliJsonSync) | function | ×2 | ×2 | Runs the own CLI with `args` once and answers the JSON it prints: the registration-time reads of the actions' specs. | `packages/agent-factory/src/actions/factory-call.ts:76-82` |
| [`factoryView`](#interface-factoryView) | function | ×2 | ×2 | The card and the agent's text of `action`'s `result`, rendered by the own CLI (`--view`); throws as… | `packages/agent-factory/src/actions/factory-call.ts:69-73` |
| [`isTaskSession`](#interface-isTaskSession) | function | ×2 | ×2 | Whether the tool runs in a factory task's session: Pi started by the runner, or a session branch holding a… | `packages/agent-factory/src/actions/factory-call.ts:92-96` |
| [`announceFactoryCallEnd`](#interface-announceFactoryCallEnd) | function | ×1 | ×1 | Tells the listeners that a factory tool call of the session `origin` ended. | `packages/agent-factory/src/actions/factory-call.ts:49-51` |
| [`onFactoryCallEnd`](#interface-onFactoryCallEnd) | function | ×1 | ×1 | Calls `listener` with the session of every factory tool call that ends in this process, failed ones too; answers how to… | `packages/agent-factory/src/actions/factory-call.ts:43-46` |
| [`toolRole`](#interface-toolRole) | function | ×1 | ×2 | The caller's role: the one the agent values assign, else coder in a session holding a task, else the supervisor. | `packages/agent-factory/src/actions/factory-call.ts:99-103` |
| [`FactoryToolCall`](#interface-FactoryToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/factory-call.ts:53` |

<a id="interface-toolError"></a>

**`toolError`** · `packages/agent-factory/src/actions/factory-call.ts:28` · constant · ×7 files · ×13 uses

```ts
export const toolError
```

<a id="interface-toolText"></a>

**`toolText`** · `packages/agent-factory/src/actions/factory-call.ts:27` · constant · ×5 files · ×12 uses

```ts
export const toolText
```

A Pi tool's text result, and its error form.

<a id="interface-factoryCall"></a>

**`factoryCall`** · `packages/agent-factory/src/actions/factory-call.ts:85-89` · function · ×4 files · ×15 uses

```ts
export async function factoryCall<N extends ActionName>(action: N, params: Record<string, unknown>, options: { cwd: string; origin?: string; signal?: AbortSignal }): Promise<ActionResult<N>>
```

Runs one core action in the own CLI (`--call`); throws the core's `FactoryError`.

<a id="interface-callFactoryToolChild"></a>

**`callFactoryToolChild`** · `packages/agent-factory/src/actions/factory-call.ts:56-66` · function · ×3 files · ×3 uses

```ts
export async function callFactoryToolChild(call: FactoryToolCall): Promise<{ text: string; result: unknown; card: FactoryCard }>
```

Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot run a `FactoryError`.

<a id="interface-toolFailureLine"></a>

**`toolFailureLine`** · `packages/agent-factory/src/actions/factory-call.ts:38` · constant · ×3 files · ×4 uses

```ts
export const toolFailureLine
```

The agent's line for a failure of a factory tool call.

<a id="interface-FACTORY_TOOL_NAME"></a>

**`FACTORY_TOOL_NAME`** · `packages/agent-factory/src/actions/factory-call.ts:30` · constant · ×2 files · ×3 uses

```ts
export const FACTORY_TOOL_NAME
```

<a id="interface-cliJsonSync"></a>

**`cliJsonSync`** · `packages/agent-factory/src/actions/factory-call.ts:76-82` · function · ×2 files · ×2 uses

```ts
export function cliJsonSync<Answer extends object>(args: string[], env: Record<string, string | undefined>): Answer
```

Runs the own CLI with `args` once and answers the JSON it prints: the registration-time reads of the actions' specs.

<a id="interface-factoryView"></a>

**`factoryView`** · `packages/agent-factory/src/actions/factory-call.ts:69-73` · function · ×2 files · ×2 uses

```ts
export async function factoryView(action: string, params: unknown, result: unknown, cwd: string): Promise<{ card: FactoryCard; text: string }>
```

The card and the agent's text of `action`'s `result`, rendered by the own CLI (`--view`); throws as `callFactoryToolChild`.

<a id="interface-isTaskSession"></a>

**`isTaskSession`** · `packages/agent-factory/src/actions/factory-call.ts:92-96` · function · ×2 files · ×2 uses

```ts
export function isTaskSession(branch: Iterable<{ type: string }>): boolean
```

Whether the tool runs in a factory task's session: Pi started by the runner, or a session branch holding a `factory-task` entry.

<a id="interface-announceFactoryCallEnd"></a>

**`announceFactoryCallEnd`** · `packages/agent-factory/src/actions/factory-call.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function announceFactoryCallEnd(origin: string): void
```

Tells the listeners that a factory tool call of the session `origin` ended.

<a id="interface-onFactoryCallEnd"></a>

**`onFactoryCallEnd`** · `packages/agent-factory/src/actions/factory-call.ts:43-46` · function · ×1 files · ×1 uses

```ts
export function onFactoryCallEnd(listener: (origin: string) => void): () => void
```

Calls `listener` with the session of every factory tool call that ends in this process, failed ones too; answers how to stop it.

<a id="interface-toolRole"></a>

**`toolRole`** · `packages/agent-factory/src/actions/factory-call.ts:99-103` · function · ×1 files · ×2 uses

```ts
export function toolRole(branch: Iterable<{ type: string }>): ToolRole
```

The caller's role: the one the agent values assign, else coder in a session holding a task, else the supervisor.

<a id="interface-FactoryToolCall"></a>

**`FactoryToolCall`** · `packages/agent-factory/src/actions/factory-call.ts:53` · type · ×0 files · ×0 uses

```ts
export type FactoryToolCall
```
