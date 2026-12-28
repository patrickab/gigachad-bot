# `packages/agent-factory/src/actions/agent-tools.ts`

The table of factory tools an agent thread can call, with each tool's parameter schema and what it does.

Consumes:
- The thread record's role and values, the map, contract, finding and app modules behind the tools
- The hand-over tools of `hand-over-tool.ts`, one per contract of `agents/contracts`

Provides:
- The tools the factory's tool server serves and `agent-call.ts` runs
- A refused or failed call answers an `isError` text the model can act on

Facts:
- The hand-over tools, `orchestration_done`, `submit_verdict`, `submit_report`, `architect_done` and `planner_done` among them, are not written out here: the table takes in all of `HAND_OVER_TOOLS`
- A tool receives the call's arguments as the model sent them through the MCP server, so each tool checks what it relies on

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/brainstorm-session.ts`](brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/actions/git-tool.ts`](git-tool.ts.md)
- [`packages/agent-factory/src/actions/hand-over-tool.ts`](hand-over-tool.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](../base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](../plan/feedback.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/task/coder-tools.ts`](../task/coder-tools.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](../views/agent-view.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](../wave/coder-seat.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/actions/git-tool.ts`](git-tool.ts.md)
- [`packages/agent-factory/src/actions/hand-over-tool.ts`](hand-over-tool.ts.md)
- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentTool`](#interface-AgentTool) | interface | ×4 | ×7 | `parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only. `listingFor` and `inOrder` serve… | `packages/agent-factory/src/actions/agent-tools.ts:84-94` |
| [`AGENT_TOOLS`](#interface-AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/actions/agent-tools.ts:601-619` |
| [`AgentToolResult`](#interface-AgentToolResult) | type | ×2 | ×3 |  | `packages/agent-factory/src/actions/agent-tools.ts:76` |
| [`SUPERVISOR_AGENT_TOOLS`](#interface-SUPERVISOR_AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/actions/agent-tools.ts:621` |
| [`isToolOfRole`](#interface-isToolOfRole) | function | ×1 | ×1 | Whether `role`'s tool list (its factory tools and other tools) names `tool`, or a thread of it may hold `tool` from an… | `packages/agent-factory/src/actions/agent-tools.ts:636-642` |
| [`AgentToolCall`](#interface-AgentToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/agent-tools.ts:75` |
| [`AgentToolListing`](#interface-AgentToolListing) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/agent-tools.ts:78` |
| [`NOTIFY_TOOL`](#interface-NOTIFY_TOOL) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/agent-tools.ts:96` |

<a id="interface-AgentTool"></a>

**`AgentTool`** · `packages/agent-factory/src/actions/agent-tools.ts:84-94` · interface · ×4 files · ×7 uses

```ts
export interface AgentTool
```

`parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only. `listingFor` and `inOrder`
serve the tool server only (`harness-bridge/tools`); `session` is undefined when no thread asks.

<a id="interface-AGENT_TOOLS"></a>

**`AGENT_TOOLS`** · `packages/agent-factory/src/actions/agent-tools.ts:601-619` · constant · ×2 files · ×2 uses

```ts
export const AGENT_TOOLS: readonly AgentTool[]
```

<a id="interface-AgentToolResult"></a>

**`AgentToolResult`** · `packages/agent-factory/src/actions/agent-tools.ts:76` · type · ×2 files · ×3 uses

```ts
export type AgentToolResult
```

<a id="interface-SUPERVISOR_AGENT_TOOLS"></a>

**`SUPERVISOR_AGENT_TOOLS`** · `packages/agent-factory/src/actions/agent-tools.ts:621` · constant · ×2 files · ×2 uses

```ts
export const SUPERVISOR_AGENT_TOOLS: readonly AgentTool[]
```

<a id="interface-isToolOfRole"></a>

**`isToolOfRole`** · `packages/agent-factory/src/actions/agent-tools.ts:636-642` · function · ×1 files · ×1 uses

```ts
export function isToolOfRole(role: string, tool: string): boolean
```

Whether `role`'s tool list (its factory tools and other tools) names `tool`, or a thread of it may hold `tool` from an
older release; an unknown role names none.

<a id="interface-AgentToolCall"></a>

**`AgentToolCall`** · `packages/agent-factory/src/actions/agent-tools.ts:75` · type · ×0 files · ×0 uses

```ts
export type AgentToolCall
```

<a id="interface-AgentToolListing"></a>

**`AgentToolListing`** · `packages/agent-factory/src/actions/agent-tools.ts:78` · type · ×0 files · ×0 uses

```ts
export type AgentToolListing
```

<a id="interface-NOTIFY_TOOL"></a>

**`NOTIFY_TOOL`** · `packages/agent-factory/src/actions/agent-tools.ts:96` · constant · ×0 files · ×0 uses

```ts
export const NOTIFY_TOOL
```
