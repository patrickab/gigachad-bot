# `genai-host/src/tools/findings.ts`

The `report_finding` tool of gigachad's MCP tool server: a chat reports what it noticed while working.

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
