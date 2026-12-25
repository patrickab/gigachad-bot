# `src/frontend/features/factory/usage.ts`

Writes the token and spend lines of factory tasks and waves

Consumes:
- The shared token and cost formats of the factory domain

Provides:
- One line of tokens in and out for timelines and reviews, and an arrow line with cost for cards and wave headers

Facts:
- The two line formats count input differently: the arrow form adds cache reads, the in/out form does not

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
| [`formatUsage`](#interface-formatUsage) | function | ×3 | ×3 |  | `src/frontend/features/factory/usage.ts:6-8` |
| [`formatFlow`](#interface-formatFlow) | function | ×2 | ×2 | Flow and spend of a wave header: `↑55k ↓12k · $3.50`, in = input plus cache reads, out = output. | `src/frontend/features/factory/usage.ts:11-13` |

<a id="interface-formatUsage"></a>

**`formatUsage`** · `src/frontend/features/factory/usage.ts:6-8` · function · ×3 files · ×3 uses

```ts
export function formatUsage(usage: { input: number; output: number }): string
```

<a id="interface-formatFlow"></a>

**`formatFlow`** · `src/frontend/features/factory/usage.ts:11-13` · function · ×2 files · ×2 uses

```ts
export function formatFlow(usage: { input: number; output: number; cost: number; cacheRead?: number }): string
```

Flow and spend of a wave header: `↑55k ↓12k · $3.50`, in = input plus cache reads, out = output.
