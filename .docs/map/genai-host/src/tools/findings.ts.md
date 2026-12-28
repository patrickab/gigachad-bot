# `genai-host/src/tools/findings.ts`

The agent tool by which a thread's agent reports a problem it noticed, stored with the repository's findings.

It uses the same library the factory's agents report with, without the backend.

Consumes:
- memory-store's exploration library and report-tool definitions
- The finding categories committed in factory.yaml on the default branch, plus the role's own
- The explainer wake of explainers.ts

Provides:
- The `report_finding` tool, listed with the categories of the thread's repository

Invariants:
- Only `categories_findings` of factory.yaml is checked; a mistake in another key is left for the factory to refuse
- The listing must never fail, or the thread loses every tool of the server: unreadable categories are logged and the defaults shown
- A call is checked against the categories its session was last listed, kept on disk for the last 1000 sessions; other sessions get the current ones
- The finding's session is the engine session, never taken from the agent
- The explainer is woken after the finding is stored; the answer neither waits for it nor fails with it

State:
- finding-categories.json in the tool state folder

Facts:
- A dismissed outcome wakes no explainer

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/engine/roleDefinition.ts`](../engine/roleDefinition.ts.md)
- [`genai-host/src/explainers.ts`](../explainers.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findingTools`](#interface-findingTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/findings.ts:60` |
| [`FindingToolsOptions`](#interface-FindingToolsOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/findings.ts:35-41` |
| [`createFindingTools`](#interface-createFindingTools) | function | ×0 | ×0 |  | `genai-host/src/tools/findings.ts:62-105` |

<a id="interface-findingTools"></a>

**`findingTools`** · `genai-host/src/tools/findings.ts:60` · constant · ×1 files · ×1 uses

```ts
export const findingTools: ToolFactory
```

<a id="interface-FindingToolsOptions"></a>

**`FindingToolsOptions`** · `genai-host/src/tools/findings.ts:35-41` · type · ×0 files · ×0 uses

```ts
export type FindingToolsOptions
```

<a id="interface-createFindingTools"></a>

**`createFindingTools`** · `genai-host/src/tools/findings.ts:62-105` · function · ×0 files · ×0 uses

```ts
export function createFindingTools(deps: ToolDeps, options: FindingToolsOptions): Tool[]
```
