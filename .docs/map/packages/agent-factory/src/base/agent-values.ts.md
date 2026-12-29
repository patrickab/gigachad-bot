# `packages/agent-factory/src/base/agent-values.ts`

Names the values the factory gives each agent, such as its role and task, and reads them for tools, hooks and shell.

Tools and hooks need to know which agent is calling them. The values are read from the assignment file whose path an environment variable names; a user's own Pi session has no such file and so no agent values.

Consumes:
- The JSON file named by `FACTORY_PI_SLOT_ASSIGNMENT`, with a `values` object; for an engine thread it is the thread record

Provides:
- The list of agent value names
- Reading one value, optional or required, and all of them
- The environment for a child process: its own minus every agent value name, plus the assignment's values

Invariants:
- A new value must be listed in the table of names, else it is not kept from child processes
- The strings never change: running threads and stored assignments hold them

Facts:
- A missing file reads as no values; an unreadable or malformed one throws
- The file is read at every call
- The session id's name is `PI_SESSION_ID`, so it too is taken from the assignment in a child's environment

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/thread-record.ts`](thread-record.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/calling-agent.ts`](../actions/calling-agent.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/git-tool.ts`](../actions/git-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](machine-usage.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](release-call.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/pi/cli-test-kit.ts`](../pi/cli-test-kit.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](../pi/register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](../wave/orchestration-closing.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AGENT_VALUE`](#interface-AGENT_VALUE) | constant | ×33 | ×124 |  | `packages/agent-factory/src/base/agent-values.ts:14-52` |
| [`agentChildEnv`](#interface-agentChildEnv) | function | ×4 | ×6 | The environment of a child process an extension starts: the pi's own, its agent values from the assignment. | `packages/agent-factory/src/base/agent-values.ts:107-111` |
| [`agentValue`](#interface-agentValue) | function | ×4 | ×19 |  | `packages/agent-factory/src/base/agent-values.ts:81-85` |
| [`AgentValueName`](#interface-AgentValueName) | type | ×3 | ×4 |  | `packages/agent-factory/src/base/agent-values.ts:54` |
| [`agentValues`](#interface-agentValues) | function | ×2 | ×2 | Every current value, for the environment of a child process. | `packages/agent-factory/src/base/agent-values.ts:100-104` |
| [`requiredAgentValue`](#interface-requiredAgentValue) | function | ×2 | ×12 | The value `name`; refused when the calling agent has none. | `packages/agent-factory/src/base/agent-values.ts:88-92` |
| [`AGENT_VALUE_NAMES`](#interface-AGENT_VALUE_NAMES) | constant | ×1 | ×1 | Every variable name an agent's tools or hooks read as an agent value. | `packages/agent-factory/src/base/agent-values.ts:57` |
| [`isScoutPi`](#interface-isScoutPi) | function | ×1 | ×1 | Whether this pi runs a scout: a scout starts no scout. | `packages/agent-factory/src/base/agent-values.ts:95-97` |

<a id="interface-AGENT_VALUE"></a>

**`AGENT_VALUE`** · `packages/agent-factory/src/base/agent-values.ts:14-52` · constant · ×33 files · ×124 uses

```ts
export const AGENT_VALUE
```

<a id="interface-agentChildEnv"></a>

**`agentChildEnv`** · `packages/agent-factory/src/base/agent-values.ts:107-111` · function · ×4 files · ×6 uses

```ts
export function agentChildEnv(): Record<string, string | undefined>
```

The environment of a child process an extension starts: the pi's own, its agent values from the assignment.

<a id="interface-agentValue"></a>

**`agentValue`** · `packages/agent-factory/src/base/agent-values.ts:81-85` · function · ×4 files · ×19 uses

```ts
export function agentValue(name: AgentValueName): string | undefined
```

<a id="interface-AgentValueName"></a>

**`AgentValueName`** · `packages/agent-factory/src/base/agent-values.ts:54` · type · ×3 files · ×4 uses

```ts
export type AgentValueName
```

<a id="interface-agentValues"></a>

**`agentValues`** · `packages/agent-factory/src/base/agent-values.ts:100-104` · function · ×2 files · ×2 uses

```ts
export function agentValues(): Record<string, string>
```

Every current value, for the environment of a child process.

<a id="interface-requiredAgentValue"></a>

**`requiredAgentValue`** · `packages/agent-factory/src/base/agent-values.ts:88-92` · function · ×2 files · ×12 uses

```ts
export function requiredAgentValue(name: AgentValueName): string
```

The value `name`; refused when the calling agent has none.

<a id="interface-AGENT_VALUE_NAMES"></a>

**`AGENT_VALUE_NAMES`** · `packages/agent-factory/src/base/agent-values.ts:57` · constant · ×1 files · ×1 uses

```ts
export const AGENT_VALUE_NAMES: readonly AgentValueName[]
```

Every variable name an agent's tools or hooks read as an agent value.

<a id="interface-isScoutPi"></a>

**`isScoutPi`** · `packages/agent-factory/src/base/agent-values.ts:95-97` · function · ×1 files · ×1 uses

```ts
export function isScoutPi(): boolean
```

Whether this pi runs a scout: a scout starts no scout.
