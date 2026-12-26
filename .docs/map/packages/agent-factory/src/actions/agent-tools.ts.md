# `packages/agent-factory/src/actions/agent-tools.ts`

The agent tool table: every factory tool an engine thread may get, Pi-free, by name. The tool server…

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/actions/git-tool.ts`](git-tool.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/actions/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](../base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](../plan/feedback.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/task/coder-tools.ts`](../task/coder-tools.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](../views/agent-view.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/actions/git-tool.ts`](git-tool.ts.md)
- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentTool`](#interface-AgentTool) | interface | ×3 | ×5 | `parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only. `listingFor` and `inOrder` serve… | `packages/agent-factory/src/actions/agent-tools.ts:72-82` |
| [`AGENT_TOOLS`](#interface-AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/actions/agent-tools.ts:567-582` |
| [`AgentToolResult`](#interface-AgentToolResult) | type | ×2 | ×3 |  | `packages/agent-factory/src/actions/agent-tools.ts:66` |
| [`SUPERVISOR_AGENT_TOOLS`](#interface-SUPERVISOR_AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/actions/agent-tools.ts:584` |
| [`isToolOfRole`](#interface-isToolOfRole) | function | ×1 | ×1 | Whether `role`'s tool list (its factory tools and other tools) names `tool`; an unknown role names none. | `packages/agent-factory/src/actions/agent-tools.ts:587-591` |
| [`AgentToolCall`](#interface-AgentToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/agent-tools.ts:65` |
| [`NOTIFY_TOOL`](#interface-NOTIFY_TOOL) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/agent-tools.ts:84` |

<a id="interface-AgentTool"></a>

**`AgentTool`** · `packages/agent-factory/src/actions/agent-tools.ts:72-82` · interface · ×3 files · ×5 uses

```ts
export interface AgentTool
```

`parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only. `listingFor` and `inOrder`
serve the tool server only (`harness-bridge/tools`).

<a id="interface-AGENT_TOOLS"></a>

**`AGENT_TOOLS`** · `packages/agent-factory/src/actions/agent-tools.ts:567-582` · constant · ×2 files · ×2 uses

```ts
export const AGENT_TOOLS: readonly AgentTool[]
```

<a id="interface-AgentToolResult"></a>

**`AgentToolResult`** · `packages/agent-factory/src/actions/agent-tools.ts:66` · type · ×2 files · ×3 uses

```ts
export type AgentToolResult
```

<a id="interface-SUPERVISOR_AGENT_TOOLS"></a>

**`SUPERVISOR_AGENT_TOOLS`** · `packages/agent-factory/src/actions/agent-tools.ts:584` · constant · ×2 files · ×2 uses

```ts
export const SUPERVISOR_AGENT_TOOLS: readonly AgentTool[]
```

<a id="interface-isToolOfRole"></a>

**`isToolOfRole`** · `packages/agent-factory/src/actions/agent-tools.ts:587-591` · function · ×1 files · ×1 uses

```ts
export function isToolOfRole(role: string, tool: string): boolean
```

Whether `role`'s tool list (its factory tools and other tools) names `tool`; an unknown role names none.

<a id="interface-AgentToolCall"></a>

**`AgentToolCall`** · `packages/agent-factory/src/actions/agent-tools.ts:65` · type · ×0 files · ×0 uses

```ts
export type AgentToolCall
```

<a id="interface-NOTIFY_TOOL"></a>

**`NOTIFY_TOOL`** · `packages/agent-factory/src/actions/agent-tools.ts:84` · constant · ×0 files · ×0 uses

```ts
export const NOTIFY_TOOL
```
