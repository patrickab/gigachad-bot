# `packages/agent-factory/src/agents/agent-roles.ts`

Defines for each agent role its prompt parts, its allowed tools and factory actions, and its Pi extension.

This is the table behind the factory's role lists: coder, documenter, reviewer, scout, orchestrator, architect and committer. Launchers read it to compose an agent's first context, and the tool filters read it to decide what a role's model may see, on Pi and on an engine thread; a thread's factory tools are granted by its role file in `roles/`, and each factory tool call it makes is checked against this table too. The user's own supervising Pi has a separate tool list here.

Consumes:
- Fixed prompt texts, and the named inputs launchers supply under the headings set here
- The agent configuration: which extensions load, which reading tools are added and which tools stay hidden

Provides:
- The order and headings of every role's system prompt and first message
- The tools and `factory` actions each role, and the supervisor, may use
- The command-line flags that start a factory Pi with only the factory's and the configured extensions and no context files, skills, prompts or themes
- The prompt cache retention of every agent in a Pi slot host, from which the cold resume scan derives the cache lifetime; engine threads are not given it

Invariants:
- A role has the `factory` tool exactly when it has at least one action
- The system prompt of a read-only role with a shell starts with its role file's text and the shell rules, after the configured prompt files
- The module imports at run time only `node:`, the prompts and the settings, because the scout runner, the coder's Pi and the slot host load it
- Every fixed text part must be an exported constant of the prompts module: composing looks up its name and throws otherwise
- The line that points to `map_read` stands only in contexts of roles offered that tool; the reviewer gets the map's index and views without it
- A role's plan value names the store of the plan it works for: on Pi its failed tool calls are logged there, or in the factory home when the value is unset

Facts:
- Tool names are literals because the modules registering them import the launchers, which import this module
- Roles that see every loaded tool still never see the context-pruning tools; the orchestrator's list names them
- A coder's or documenter's repository role prompt does not come from this table: on Pi the extension adds it as a section, on an engine thread the task runner appends it to the system prompt
- The scout's plan value is separate from the value naming its map store, which its map tools read
- The committer has no extension, no shell and no shell rules in its prompt: the diff is in its first message
- The supervisor's Pi loads the plugin without the visibility filter, and its `factory` tool leaves out repair actions that stay callable

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](thread-agent.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](../pi/agent-values.ts.md)
- [`packages/agent-factory/src/pi/cli-test-kit.ts`](../pi/cli-test-kit.ts.md)
- [`packages/agent-factory/src/pi/factory-agent.ts`](../pi/factory-agent.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](../pi/map-tools.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](../pi/register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](../pi/tool.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host-runner.ts`](../pool/pi-slot-host-runner.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentRole`](#interface-AgentRole) | type | ×14 | ×28 |  | `packages/agent-factory/src/agents/agent-roles.ts:212` |
| [`AGENT_ROLE_ENV`](#interface-AGENT_ROLE_ENV) | constant | ×10 | ×15 |  | `packages/agent-factory/src/agents/agent-roles.ts:284` |
| [`ROLES`](#interface-ROLES) | constant | ×10 | ×15 |  | `packages/agent-factory/src/agents/agent-roles.ts:101-210` |
| [`AGENT_ROLES`](#interface-AGENT_ROLES) | constant | ×4 | ×9 |  | `packages/agent-factory/src/agents/agent-roles.ts:213` |
| [`ToolRole`](#interface-ToolRole) | type | ×4 | ×10 | A role that sees tools: an agent role, or the user's own pi. | `packages/agent-factory/src/agents/agent-roles.ts:219` |
| [`RoleRow`](#interface-RoleRow) | interface | ×3 | ×6 | - `fastSystem`: the system prompt of a fast-lane task, for the roles a task runs as | `packages/agent-factory/src/agents/agent-roles.ts:50-57` |
| [`CACHE_RETENTION`](#interface-CACHE_RETENTION) | constant | ×2 | ×3 | The one cache retention of every agent's pi. | `packages/agent-factory/src/agents/agent-roles.ts:288` |
| [`roleTools`](#interface-roleTools) | function | ×2 | ×2 | The tools and `factory` actions a role may use. | `packages/agent-factory/src/agents/agent-roles.ts:277-282` |
| [`visibleTools`](#interface-visibleTools) | function | ×2 | ×2 | The subset of `loaded` that the role's model sees; the configured hidden tools never. | `packages/agent-factory/src/agents/agent-roles.ts:298-305` |
| [`ContextRole`](#interface-ContextRole) | type | ×1 | ×1 | One launch context: a role, or a role's message kind where its first message differs. | `packages/agent-factory/src/agents/agent-roles.ts:216` |
| [`PRUNING_TOOLS`](#interface-PRUNING_TOOLS) | constant | ×1 | ×1 | pi-context-prune's tools: only the long-lived orchestrator prunes its context; the other roles' sessions are short | `packages/agent-factory/src/agents/agent-roles.ts:72` |
| [`SUPERVISOR_TOOLS`](#interface-SUPERVISOR_TOOLS) | constant | ×1 | ×1 | The user's own pi: it loads the plugin directly, without the visibility filter. The rest is reached by `help {about}`… | `packages/agent-factory/src/agents/agent-roles.ts:226-274` |
| [`VISIBILITY_TOOL`](#interface-VISIBILITY_TOOL) | constant | ×1 | ×4 |  | `packages/agent-factory/src/agents/agent-roles.ts:285` |
| [`extensionArgs`](#interface-extensionArgs) | function | ×1 | ×1 | The pi argv part every factory pi gets: only the factory's extensions, no context files, skills, prompts or themes. | `packages/agent-factory/src/agents/agent-roles.ts:308-311` |
| [`FACTORY_TOOLS`](#interface-FACTORY_TOOLS) | constant | ×0 | ×0 | Every tool a factory extension registers. | `packages/agent-factory/src/agents/agent-roles.ts:291-295` |
| [`RoleTools`](#interface-RoleTools) | interface | ×0 | ×0 | - `actions`: the `factory` tool's actions the role may call; literals (`as const`, `satisfies`), which… | `packages/agent-factory/src/agents/agent-roles.ts:38-42` |

<a id="interface-AgentRole"></a>

**`AgentRole`** · `packages/agent-factory/src/agents/agent-roles.ts:212` · type · ×14 files · ×28 uses

```ts
export type AgentRole
```

<a id="interface-AGENT_ROLE_ENV"></a>

**`AGENT_ROLE_ENV`** · `packages/agent-factory/src/agents/agent-roles.ts:284` · constant · ×10 files · ×15 uses

```ts
export const AGENT_ROLE_ENV
```

<a id="interface-ROLES"></a>

**`ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:101-210` · constant · ×10 files · ×15 uses

```ts
export const ROLES
```

<a id="interface-AGENT_ROLES"></a>

**`AGENT_ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:213` · constant · ×4 files · ×9 uses

```ts
export const AGENT_ROLES
```

<a id="interface-ToolRole"></a>

**`ToolRole`** · `packages/agent-factory/src/agents/agent-roles.ts:219` · type · ×4 files · ×10 uses

```ts
export type ToolRole
```

A role that sees tools: an agent role, or the user's own pi.

<a id="interface-RoleRow"></a>

**`RoleRow`** · `packages/agent-factory/src/agents/agent-roles.ts:50-57` · interface · ×3 files · ×6 uses

```ts
export interface RoleRow
```

- `fastSystem`: the system prompt of a fast-lane task, for the roles a task runs as
- `firstMessages`: the first message per context role: the role's own, plus a message kind where it differs
- `extension`: the factory extension module `pi/factory-agent.ts` runs for the role; absent: the role has no factory tool
- `planValue`: the agent value naming the role's plan store; without one, a coder kind's plan is its task's

<a id="interface-CACHE_RETENTION"></a>

**`CACHE_RETENTION`** · `packages/agent-factory/src/agents/agent-roles.ts:288` · constant · ×2 files · ×3 uses

```ts
export const CACHE_RETENTION: "short" | "long"
```

The one cache retention of every agent's pi.

<a id="interface-roleTools"></a>

**`roleTools`** · `packages/agent-factory/src/agents/agent-roles.ts:277-282` · function · ×2 files · ×2 uses

```ts
export function roleTools(role: ToolRole): RoleTools
```

The tools and `factory` actions a role may use.

<a id="interface-visibleTools"></a>

**`visibleTools`** · `packages/agent-factory/src/agents/agent-roles.ts:298-305` · function · ×2 files · ×2 uses

```ts
export function visibleTools(role: AgentRole, loaded: readonly string[]): string[]
```

The subset of `loaded` that the role's model sees; the configured hidden tools never.

<a id="interface-ContextRole"></a>

**`ContextRole`** · `packages/agent-factory/src/agents/agent-roles.ts:216` · type · ×1 files · ×1 uses

```ts
export type ContextRole
```

One launch context: a role, or a role's message kind where its first message differs.

<a id="interface-PRUNING_TOOLS"></a>

**`PRUNING_TOOLS`** · `packages/agent-factory/src/agents/agent-roles.ts:72` · constant · ×1 files · ×1 uses

```ts
export const PRUNING_TOOLS
```

pi-context-prune's tools: only the long-lived orchestrator prunes its context; the other roles' sessions are short

<a id="interface-SUPERVISOR_TOOLS"></a>

**`SUPERVISOR_TOOLS`** · `packages/agent-factory/src/agents/agent-roles.ts:226-274` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_TOOLS
```

The user's own pi: it loads the plugin directly, without the visibility filter.
The rest is reached by `help {about}` and the CLI; it holds every action the factory calls itself as "supervisor".
The `factory` tool leaves out the repair-marked ones (`offeredActions`); they stay callable.

<a id="interface-VISIBILITY_TOOL"></a>

**`VISIBILITY_TOOL`** · `packages/agent-factory/src/agents/agent-roles.ts:285` · constant · ×1 files · ×4 uses

```ts
export const VISIBILITY_TOOL
```

<a id="interface-extensionArgs"></a>

**`extensionArgs`** · `packages/agent-factory/src/agents/agent-roles.ts:308-311` · function · ×1 files · ×1 uses

```ts
export function extensionArgs(): string[]
```

The pi argv part every factory pi gets: only the factory's extensions, no context files, skills, prompts or themes.

<a id="interface-FACTORY_TOOLS"></a>

**`FACTORY_TOOLS`** · `packages/agent-factory/src/agents/agent-roles.ts:291-295` · constant · ×0 files · ×0 uses

```ts
export const FACTORY_TOOLS: ReadonlySet<string>
```

Every tool a factory extension registers.

<a id="interface-RoleTools"></a>

**`RoleTools`** · `packages/agent-factory/src/agents/agent-roles.ts:38-42` · interface · ×0 files · ×0 uses

```ts
export interface RoleTools
```

- `actions`: the `factory` tool's actions the role may call; literals (`as const`, `satisfies`), which `actions/factory-tool.ts` checks are actions
- `factoryTools`: tools of factory extensions the role sees; holds "factory" exactly when it has actions
- `otherTools`: tools of pi and other extensions; "every-loaded" = every loaded non-factory, non-hidden tool; a list
  gets the configured reading tools beside it
