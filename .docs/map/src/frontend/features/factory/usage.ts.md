# `src/frontend/features/factory/usage.ts`

Formats token counts and cost of factory tasks and waves for the timeline, board cards and wave containers.

Consumes:
- formatCost from lib/domain/factory

Provides:
- formatTokens: compact count
- formatUsage: 'in / out' with input uncached only
- formatFlow: ↑(input+cacheRead) ↓output · cost

Facts:
- formatUsage shows Usage.input, which is uncached input; formatFlow adds cacheRead (not cacheWrite)
- The brainstorm AgentLine does not use these: it uses formatTokens from pi/subagents

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)
- [`src/frontend/features/factory/ReviewStep.tsx`](ReviewStep.tsx.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](TaskHandoff.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](TaskTimeline.tsx.md)
- [`src/frontend/features/factory/WaveTree.tsx`](WaveTree.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatUsage`](#interface-formatUsage) | function | ×3 | ×3 |  | `src/frontend/features/factory/usage.ts:13-15` |
| [`formatFlow`](#interface-formatFlow) | function | ×2 | ×2 | Flow and spend of a wave header: `↑55k ↓12k · $3.50`, in = input plus cache reads, out = output. | `src/frontend/features/factory/usage.ts:18-20` |
| [`formatTokens`](#interface-formatTokens) | function | ×0 | ×0 | Token count, compact from a thousand on: 950, 1.2k, 48k, 3.1M. | `src/frontend/features/factory/usage.ts:7-11` |

<a id="interface-formatUsage"></a>

**`formatUsage`** · `src/frontend/features/factory/usage.ts:13-15` · function · ×3 files · ×3 uses

```ts
export function formatUsage(usage: { input: number; output: number }): string
```

<a id="interface-formatFlow"></a>

**`formatFlow`** · `src/frontend/features/factory/usage.ts:18-20` · function · ×2 files · ×2 uses

```ts
export function formatFlow(usage: { input: number; output: number; cost: number; cacheRead?: number }): string
```

Flow and spend of a wave header: `↑55k ↓12k · $3.50`, in = input plus cache reads, out = output.

<a id="interface-formatTokens"></a>

**`formatTokens`** · `src/frontend/features/factory/usage.ts:7-11` · function · ×0 files · ×0 uses

```ts
export function formatTokens(count: number): string
```

Token count, compact from a thousand on: 950, 1.2k, 48k, 3.1M.
