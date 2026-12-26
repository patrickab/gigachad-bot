# `packages/agent-factory/src/plan/architecture-result.ts`

What `architect_done` takes and does: the architect's answer format, and `recordArchitecture`, which the architect's…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](../wave/orchestration-closing.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ARCHITECT_DONE_PARAMS`](#interface-ARCHITECT_DONE_PARAMS) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/architecture-result.ts:14-19` |
| [`ARCHITECT_DONE_TOOL`](#interface-ARCHITECT_DONE_TOOL) | constant | ×1 | ×2 |  | `packages/agent-factory/src/plan/architecture-result.ts:11` |
| [`recordArchitecture`](#interface-recordArchitecture) | function | ×1 | ×1 | `architect_done`'s effect: checks the decisions and that the plan's store `store` holds every contract named. | `packages/agent-factory/src/plan/architecture-result.ts:23-31` |
| [`ArchitectDoneParams`](#interface-ArchitectDoneParams) | type | ×0 | ×0 |  | `packages/agent-factory/src/plan/architecture-result.ts:20` |

<a id="interface-ARCHITECT_DONE_PARAMS"></a>

**`ARCHITECT_DONE_PARAMS`** · `packages/agent-factory/src/plan/architecture-result.ts:14-19` · constant · ×1 files · ×1 uses

```ts
export const ARCHITECT_DONE_PARAMS
```

<a id="interface-ARCHITECT_DONE_TOOL"></a>

**`ARCHITECT_DONE_TOOL`** · `packages/agent-factory/src/plan/architecture-result.ts:11` · constant · ×1 files · ×2 uses

```ts
export const ARCHITECT_DONE_TOOL
```

<a id="interface-recordArchitecture"></a>

**`recordArchitecture`** · `packages/agent-factory/src/plan/architecture-result.ts:23-31` · function · ×1 files · ×1 uses

```ts
export async function recordArchitecture(store: string, params: ArchitectDoneParams): Promise<{ decisions: WaveDecision[]; specifications: SpecificationContracts[] }>
```

`architect_done`'s effect: checks the decisions and that the plan's store `store` holds every contract named.

<a id="interface-ArchitectDoneParams"></a>

**`ArchitectDoneParams`** · `packages/agent-factory/src/plan/architecture-result.ts:20` · type · ×0 files · ×0 uses

```ts
export type ArchitectDoneParams
```
