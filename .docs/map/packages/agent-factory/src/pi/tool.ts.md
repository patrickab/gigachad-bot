# `packages/agent-factory/src/pi/tool.ts`

The factory tool in Pi, and the way every Pi module runs factory actions: in a fresh CLI process

Agents look up and steer factory work through one tool that takes an action name. Every action runs in a new child process of the factory's CLI, from the release the session loaded. The other modules of this directory make their own action calls the same way.

Consumes:
- The CLI of the factory root this module was loaded from; action calls run through the one spawn in base/release-call.ts, the schema reads through a blocking spawn of this module
- The current agent's values, for the caller's role and the child's environment

Provides:
- The `factory` tool with the description and schema of the role assigned at registration, the supervisor's when none is; the role itself is checked at each call
- Typed calls of core actions for the plugin's own modules, which throw the core's error
- The card and text of an action's result, as the session's own release renders them
- The caller's role: the assigned one, else coder in a session holding a task, else supervisor

Invariants:
- The modules of this directory run core actions through the CLI child; the brainstorm tool's start of an approved plan, the work of `plans.start`, runs in the session's own process when that runs the current release
- A call never follows a promotion to another release; only a starting action goes on into the release its start runs on, inside the child
- Each tool call passes the session id as origin: notices of the work it starts go there
- A tool failure is always an error result without details

Facts:
- In a checkout only the action calls run through fresh code: the tool's schema is read once at registration, so a changed schema needs a new registration
- A plugin call without an origin clears the session id in the child, which would otherwise take this session for the origin
- A plugin call skips the role check that a tool call gets
- Starting a scout from a session without a task goes through the scout tracker instead of the plain child call, so that waiting works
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
- [`packages/agent-factory/src/pi/cards-tui.ts`](cards-tui.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](../views/agent-view.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/defaults-command.ts`](defaults-command.ts.md)
- [`packages/agent-factory/src/pi/factory-agent.ts`](factory-agent.ts.md)
- [`packages/agent-factory/src/pi/feedback-tool.ts`](feedback-tool.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](notifier.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](task-detail-tui.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolError`](#interface-toolError) | constant | ×7 | ×15 |  | `packages/agent-factory/src/pi/tool.ts:31` |
| [`toolText`](#interface-toolText) | constant | ×6 | ×17 | A Pi tool's text result, and its error form. | `packages/agent-factory/src/pi/tool.ts:30` |
| [`factoryCall`](#interface-factoryCall) | function | ×4 | ×13 | Runs one core action in the own CLI (`--call`); throws the core's `FactoryError`. | `packages/agent-factory/src/pi/tool.ts:71-75` |
| [`FACTORY_TOOL_NAME`](#interface-FACTORY_TOOL_NAME) | constant | ×2 | ×6 |  | `packages/agent-factory/src/pi/tool.ts:33` |
| [`callFactoryToolChild`](#interface-callFactoryToolChild) | function | ×2 | ×3 | Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot… | `packages/agent-factory/src/pi/tool.ts:46-52` |
| [`cliJsonSync`](#interface-cliJsonSync) | function | ×2 | ×3 | Runs the own CLI with `args` once and answers the JSON it prints: the registration-time reads of the actions' specs. | `packages/agent-factory/src/pi/tool.ts:62-68` |
| [`registerFactoryTool`](#interface-registerFactoryTool) | function | ×2 | ×8 | `view`: the session's card switch (`registerCardRenderers`), shared with the notices. `exposure`: a supervisor session… | `packages/agent-factory/src/pi/tool.ts:93-133` |
| [`toolFailureLine`](#interface-toolFailureLine) | constant | ×2 | ×4 | The agent's line for a failure of a factory tool call. | `packages/agent-factory/src/pi/tool.ts:41` |
| [`factoryView`](#interface-factoryView) | function | ×1 | ×1 | The card and the agent's text of `action`'s `result`, rendered by the own CLI (`--view`); throws as… | `packages/agent-factory/src/pi/tool.ts:55-59` |
| [`isTaskSession`](#interface-isTaskSession) | function | ×1 | ×2 | Whether the tool runs in a factory task's session: Pi started by the runner, or a session branch holding a… | `packages/agent-factory/src/pi/tool.ts:78-82` |
| [`FactoryToolCall`](#interface-FactoryToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/tool.ts:43` |
| [`toolRole`](#interface-toolRole) | function | ×0 | ×0 | The caller's role: the assigned one in a factory pi, else coder in a session holding a task, else the supervisor. | `packages/agent-factory/src/pi/tool.ts:85-89` |

<a id="interface-toolError"></a>

**`toolError`** · `packages/agent-factory/src/pi/tool.ts:31` · constant · ×7 files · ×15 uses

```ts
export const toolError
```

<a id="interface-toolText"></a>

**`toolText`** · `packages/agent-factory/src/pi/tool.ts:30` · constant · ×6 files · ×17 uses

```ts
export const toolText
```

A Pi tool's text result, and its error form.

<a id="interface-factoryCall"></a>

**`factoryCall`** · `packages/agent-factory/src/pi/tool.ts:71-75` · function · ×4 files · ×13 uses

```ts
export async function factoryCall<N extends ActionName>(action: N, params: Record<string, unknown>, options: { cwd: string; origin?: string; signal?: AbortSignal }): Promise<ActionResult<N>>
```

Runs one core action in the own CLI (`--call`); throws the core's `FactoryError`.

<a id="interface-FACTORY_TOOL_NAME"></a>

**`FACTORY_TOOL_NAME`** · `packages/agent-factory/src/pi/tool.ts:33` · constant · ×2 files · ×6 uses

```ts
export const FACTORY_TOOL_NAME
```

<a id="interface-callFactoryToolChild"></a>

**`callFactoryToolChild`** · `packages/agent-factory/src/pi/tool.ts:46-52` · function · ×2 files · ×3 uses

```ts
export async function callFactoryToolChild(call: FactoryToolCall): Promise<{ text: string; result: unknown; card: FactoryCard }>
```

Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot run a `FactoryError`.

<a id="interface-cliJsonSync"></a>

**`cliJsonSync`** · `packages/agent-factory/src/pi/tool.ts:62-68` · function · ×2 files · ×3 uses

```ts
export function cliJsonSync<Answer extends object>(args: string[], env: Record<string, string | undefined>): Answer
```

Runs the own CLI with `args` once and answers the JSON it prints: the registration-time reads of the actions' specs.

<a id="interface-registerFactoryTool"></a>

**`registerFactoryTool`** · `packages/agent-factory/src/pi/tool.ts:93-133` · function · ×2 files · ×8 uses

```ts
export function registerFactoryTool(
  pi: ExtensionAPI,
  scouts?: ScoutTracker,
  view: CardSwitch = { agentText: false },
  exposure: ToolExposure = "direct",
): void
```

`view`: the session's card switch (`registerCardRenderers`), shared with the notices.
`exposure`: a supervisor session passes `hidden` until the user asks for the factory; re-register to change.

<a id="interface-toolFailureLine"></a>

**`toolFailureLine`** · `packages/agent-factory/src/pi/tool.ts:41` · constant · ×2 files · ×4 uses

```ts
export const toolFailureLine
```

The agent's line for a failure of a factory tool call.

<a id="interface-factoryView"></a>

**`factoryView`** · `packages/agent-factory/src/pi/tool.ts:55-59` · function · ×1 files · ×1 uses

```ts
export async function factoryView(action: string, params: unknown, result: unknown, cwd: string): Promise<{ card: FactoryCard; text: string }>
```

The card and the agent's text of `action`'s `result`, rendered by the own CLI (`--view`); throws as `callFactoryToolChild`.

<a id="interface-isTaskSession"></a>

**`isTaskSession`** · `packages/agent-factory/src/pi/tool.ts:78-82` · function · ×1 files · ×2 uses

```ts
export function isTaskSession(branch: Iterable<{ type: string }>): boolean
```

Whether the tool runs in a factory task's session: Pi started by the runner, or a session branch holding a `factory-task` entry.

<a id="interface-FactoryToolCall"></a>

**`FactoryToolCall`** · `packages/agent-factory/src/pi/tool.ts:43` · type · ×0 files · ×0 uses

```ts
export type FactoryToolCall
```

<a id="interface-toolRole"></a>

**`toolRole`** · `packages/agent-factory/src/pi/tool.ts:85-89` · function · ×0 files · ×0 uses

```ts
export function toolRole(branch: Iterable<{ type: string }>): ToolRole
```

The caller's role: the assigned one in a factory pi, else coder in a session holding a task, else the supervisor.
