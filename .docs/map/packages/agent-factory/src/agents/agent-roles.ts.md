# `packages/agent-factory/src/agents/agent-roles.ts`

Defines for each agent role its prompt parts and its allowed tools and factory actions.

This is the table behind the factory's role lists: coder, documenter, reviewer, scout, orchestrator and architect. It holds what the factory adds to each role's definition (`agents/<role>.md` at the repository's root): launchers read it to compose an agent's first context, and the tool filters read it to decide what a role's model may see. It is the one list of a role's factory tools, from which a thread's tool grant and limit derive; the user's own supervising Pi has a separate tool list here.

Consumes:
- Fixed prompt texts, and the named inputs launchers supply under the headings set here
- The role definitions, whose tools are the built-in tools of every role but coder and documenter
- The agent configuration: which reading tools are added and which tools stay hidden

Provides:
- The order and headings of every role's system prompt after its definition, and of its first message
- The architect gets the repository map (index and every directory's view) in its system prompt, not in its first message
- Which shared prompt fragments each role and the fast lane get; the documenter gets shared ones alone
- The tools and `factory` actions each role, and the supervisor, may use
- The factory tools a role's thread is granted from the tool server: the role's factory tools less those its launch withholds
- Which prompt parts are about which tool, so a launch without that tool is not told about it
- The names of roles that no longer run (planner, explainer, committer), so readers of stored records still know them
- The place where a role declares finding categories of its own, added to the repository's; no row declares any
- The prompt cache retention of every agent, from which the cold resume scan derives the cache lifetime; engine threads are not given it

Invariants:
- A role has the `factory` tool exactly when it has at least one action
- A read-only role's row puts its protocol before the shell rules in the system prompt; the configured prompt files and the definition's prompt come before both
- Architect and orchestrator get the rules of links between goals in their system prompt: the orchestrator's protocol refers to them by heading
- Every fixed text part must be an exported constant of the prompts module: composing looks up its name and throws otherwise
- A read-only role's other tools are read from its definition only when asked for: code at module scope must not read them, since every Pi session loads this table

Facts:
- A role that hands over by a contract lists the contract's name among its factory tools, or a run on a new thread fails as it starts
- Tool names are literals because the modules defining the tools import the launchers, which import this module
- Roles that see every loaded tool still never see the context-pruning tools; the orchestrator's list names them
- A coder's or documenter's repository role prompt does not come from this table: the task runner appends it to a thread's system prompt
- The scout's plan value is separate from the value naming its map store, which its map tools read
- The scout's row lists `map_write` and `report_finding`; a scout that judges findings has both withheld at launch (`scout-runner.ts`)
- The supervisor's `factory` tool leaves out repair actions that stay callable
- The reviewer has `map_read` but not `map_write`: it reads the map and writes none of it

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-definitions.ts`](agent-definitions.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](../actions/actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-definitions.ts`](agent-definitions.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](subagents.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](thread-agent.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](thread-launch.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](../stats/insights-errors.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentRole`](#interface-AgentRole) | type | ×13 | ×28 |  | `packages/agent-factory/src/agents/agent-roles.ts:240` |
| [`ROLES`](#interface-ROLES) | constant | ×6 | ×9 |  | `packages/agent-factory/src/agents/agent-roles.ts:128-238` |
| [`FORMER_AGENT_ROLES`](#interface-FORMER_AGENT_ROLES) | constant | ×4 | ×5 | The roles that no longer run, for readers of stored records alone: those keep the names as they were written. | `packages/agent-factory/src/agents/agent-roles.ts:243` |
| [`ToolRole`](#interface-ToolRole) | type | ×4 | ×13 | A role that sees tools: an agent role, or the user's own pi. | `packages/agent-factory/src/agents/agent-roles.ts:251` |
| [`AGENT_ROLES`](#interface-AGENT_ROLES) | constant | ×3 | ×6 |  | `packages/agent-factory/src/agents/agent-roles.ts:241` |
| [`RecordedAgentRole`](#interface-RecordedAgentRole) | type | ×3 | ×5 | A role as a stored record names it. | `packages/agent-factory/src/agents/agent-roles.ts:245` |
| [`RoleRow`](#interface-RoleRow) | interface | ×3 | ×4 | - `system`: the system prompt after the role's definition | `packages/agent-factory/src/agents/agent-roles.ts:66-73` |
| [`roleTools`](#interface-roleTools) | function | ×2 | ×2 | The tools and `factory` actions a role may use. | `packages/agent-factory/src/agents/agent-roles.ts:323-328` |
| [`CACHE_RETENTION`](#interface-CACHE_RETENTION) | constant | ×1 | ×2 | The prompt cache retention that `stats/cold-resumes.ts` assumes for every agent; it sets none. | `packages/agent-factory/src/agents/agent-roles.ts:331` |
| [`ContextRole`](#interface-ContextRole) | type | ×1 | ×1 | One launch context: a role, or a role's message kind where its first message differs. | `packages/agent-factory/src/agents/agent-roles.ts:248` |
| [`PRUNING_TOOLS`](#interface-PRUNING_TOOLS) | constant | ×1 | ×1 | pi-context-prune's tools: only the long-lived orchestrator prunes its context; the other roles' sessions are short | `packages/agent-factory/src/agents/agent-roles.ts:89` |
| [`SUPERVISOR_TOOLS`](#interface-SUPERVISOR_TOOLS) | constant | ×1 | ×1 | The user's own pi: it loads the plugin directly, without the visibility filter. The rest is reached by `help {about}`… | `packages/agent-factory/src/agents/agent-roles.ts:258-309` |
| [`SUPERVISOR_UNLISTED`](#interface-SUPERVISOR_UNLISTED) | constant | ×1 | ×1 | Actions the user's own pi may call but its `factory` tool does not list: agents hardly ever need them, the app and the… | `packages/agent-factory/src/agents/agent-roles.ts:312-315` |
| [`threadServerTools`](#interface-threadServerTools) | function | ×1 | ×2 | The factory tools a thread of `role` is granted from the tool server, less those its launch withholds. | `packages/agent-factory/src/agents/agent-roles.ts:318-320` |
| [`visibleTools`](#interface-visibleTools) | function | ×1 | ×1 | The subset of `loaded` that the role's model sees; the configured hidden tools never. | `packages/agent-factory/src/agents/agent-roles.ts:340-347` |
| [`FACTORY_TOOLS`](#interface-FACTORY_TOOLS) | constant | ×0 | ×0 | Every factory tool. | `packages/agent-factory/src/agents/agent-roles.ts:334-337` |
| [`RoleTools`](#interface-RoleTools) | interface | ×0 | ×0 | - `actions`: the `factory` tool's actions the role may call; literals (`as const`, `satisfies`), which… | `packages/agent-factory/src/agents/agent-roles.ts:53-57` |

<a id="interface-AgentRole"></a>

**`AgentRole`** · `packages/agent-factory/src/agents/agent-roles.ts:240` · type · ×13 files · ×28 uses

```ts
export type AgentRole
```

<a id="interface-ROLES"></a>

**`ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:128-238` · constant · ×6 files · ×9 uses

```ts
export const ROLES
```

<a id="interface-FORMER_AGENT_ROLES"></a>

**`FORMER_AGENT_ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:243` · constant · ×4 files · ×5 uses

```ts
export const FORMER_AGENT_ROLES
```

The roles that no longer run, for readers of stored records alone: those keep the names as they were written.

<a id="interface-ToolRole"></a>

**`ToolRole`** · `packages/agent-factory/src/agents/agent-roles.ts:251` · type · ×4 files · ×13 uses

```ts
export type ToolRole
```

A role that sees tools: an agent role, or the user's own pi.

<a id="interface-AGENT_ROLES"></a>

**`AGENT_ROLES`** · `packages/agent-factory/src/agents/agent-roles.ts:241` · constant · ×3 files · ×6 uses

```ts
export const AGENT_ROLES
```

<a id="interface-RecordedAgentRole"></a>

**`RecordedAgentRole`** · `packages/agent-factory/src/agents/agent-roles.ts:245` · type · ×3 files · ×5 uses

```ts
export type RecordedAgentRole
```

A role as a stored record names it.

<a id="interface-RoleRow"></a>

**`RoleRow`** · `packages/agent-factory/src/agents/agent-roles.ts:66-73` · interface · ×3 files · ×4 uses

```ts
export interface RoleRow
```

- `system`: the system prompt after the role's definition
- `fastSystem`: the whole system prompt of a fast-lane task, for the roles a task runs as
- `firstMessages`: the first message per context role: the role's own, plus a message kind where it differs
- `planValue`: the agent value naming the role's plan store; without one, a coder kind's plan is its task's
- `findingCategories`: what only this role may report a finding as; a name the repository declares too fails the launch

<a id="interface-roleTools"></a>

**`roleTools`** · `packages/agent-factory/src/agents/agent-roles.ts:323-328` · function · ×2 files · ×2 uses

```ts
export function roleTools(role: ToolRole): RoleTools
```

The tools and `factory` actions a role may use.

<a id="interface-CACHE_RETENTION"></a>

**`CACHE_RETENTION`** · `packages/agent-factory/src/agents/agent-roles.ts:331` · constant · ×1 files · ×2 uses

```ts
export const CACHE_RETENTION: "short" | "long"
```

The prompt cache retention that `stats/cold-resumes.ts` assumes for every agent; it sets none.

<a id="interface-ContextRole"></a>

**`ContextRole`** · `packages/agent-factory/src/agents/agent-roles.ts:248` · type · ×1 files · ×1 uses

```ts
export type ContextRole
```

One launch context: a role, or a role's message kind where its first message differs.

<a id="interface-PRUNING_TOOLS"></a>

**`PRUNING_TOOLS`** · `packages/agent-factory/src/agents/agent-roles.ts:89` · constant · ×1 files · ×1 uses

```ts
export const PRUNING_TOOLS
```

pi-context-prune's tools: only the long-lived orchestrator prunes its context; the other roles' sessions are short

<a id="interface-SUPERVISOR_TOOLS"></a>

**`SUPERVISOR_TOOLS`** · `packages/agent-factory/src/agents/agent-roles.ts:258-309` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_TOOLS
```

The user's own pi: it loads the plugin directly, without the visibility filter.
The rest is reached by `help {about}` and the CLI; it holds every action the factory calls itself as "supervisor".
The `factory` tool leaves out the repair-marked ones (`offeredActions`); they stay callable.

<a id="interface-SUPERVISOR_UNLISTED"></a>

**`SUPERVISOR_UNLISTED`** · `packages/agent-factory/src/agents/agent-roles.ts:312-315` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_UNLISTED: ReadonlySet<string>
```

Actions the user's own pi may call but its `factory` tool does not list: agents hardly ever need them, the app and the CLI do.

<a id="interface-threadServerTools"></a>

**`threadServerTools`** · `packages/agent-factory/src/agents/agent-roles.ts:318-320` · function · ×1 files · ×2 uses

```ts
export function threadServerTools(role: AgentRole, withheldTools: readonly string[] = []): string[]
```

The factory tools a thread of `role` is granted from the tool server, less those its launch withholds.

<a id="interface-visibleTools"></a>

**`visibleTools`** · `packages/agent-factory/src/agents/agent-roles.ts:340-347` · function · ×1 files · ×1 uses

```ts
export function visibleTools(role: AgentRole, loaded: readonly string[]): string[]
```

The subset of `loaded` that the role's model sees; the configured hidden tools never.

<a id="interface-FACTORY_TOOLS"></a>

**`FACTORY_TOOLS`** · `packages/agent-factory/src/agents/agent-roles.ts:334-337` · constant · ×0 files · ×0 uses

```ts
export const FACTORY_TOOLS: ReadonlySet<string>
```

Every factory tool.

<a id="interface-RoleTools"></a>

**`RoleTools`** · `packages/agent-factory/src/agents/agent-roles.ts:53-57` · interface · ×0 files · ×0 uses

```ts
export interface RoleTools
```

- `actions`: the `factory` tool's actions the role may call; literals (`as const`, `satisfies`), which `actions/factory-tool.ts` checks are actions
- `factoryTools`: tools of factory extensions the role sees; holds "factory" exactly when it has actions
- `otherTools`: tools of pi and other extensions; "every-loaded" = every loaded non-factory, non-hidden tool; a list
  gets the configured reading tools beside it
