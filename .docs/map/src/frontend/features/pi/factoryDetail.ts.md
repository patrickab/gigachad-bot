# `src/frontend/features/pi/factoryDetail.ts`

Pure markdown builders for the factory's agent windows (features/factory AgentWindow): an orchestrator's contracts,…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](../factory/AgentWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryScout`](#interface-FactoryScout) | interface | ×1 | ×1 | The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types. | `src/frontend/features/pi/factoryDetail.ts:12-21` |
| [`orchestratorDetail`](#interface-orchestratorDetail) | function | ×1 | ×1 | An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked… | `src/frontend/features/pi/factoryDetail.ts:36-50` |
| [`planDetail`](#interface-planDetail) | function | ×1 | ×1 | The plan's stage, then by specification what was asked and where it stands, then the waves serving no specification. | `src/frontend/features/pi/factoryDetail.ts:128-138` |
| [`reviewerDetail`](#interface-reviewerDetail) | function | ×1 | ×1 | A wave's reviewer: its task reviews, then its wave reviews, each with findings. | `src/frontend/features/pi/factoryDetail.ts:64-73` |
| [`scoutDetail`](#interface-scoutDetail) | function | ×1 | ×1 | A scout: its state, concern and questions, then its report once written. | `src/frontend/features/pi/factoryDetail.ts:109-118` |

<a id="interface-FactoryScout"></a>

**`FactoryScout`** · `src/frontend/features/pi/factoryDetail.ts:12-21` · interface · ×1 files · ×1 uses

```ts
export interface FactoryScout
```

The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types.

<a id="interface-orchestratorDetail"></a>

**`orchestratorDetail`** · `src/frontend/features/pi/factoryDetail.ts:36-50` · function · ×1 files · ×1 uses

```ts
export function orchestratorDetail(orchestrator: FactoryOrchestrator): string
```

An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked with its answers.

<a id="interface-planDetail"></a>

**`planDetail`** · `src/frontend/features/pi/factoryDetail.ts:128-138` · function · ×1 files · ×1 uses

```ts
export function planDetail(plan: FactoryPlan): string
```

The plan's stage, then by specification what was asked and where it stands, then the waves serving no specification.

<a id="interface-reviewerDetail"></a>

**`reviewerDetail`** · `src/frontend/features/pi/factoryDetail.ts:64-73` · function · ×1 files · ×1 uses

```ts
export function reviewerDetail(wave: FactoryWaveDetail): string
```

A wave's reviewer: its task reviews, then its wave reviews, each with findings.

<a id="interface-scoutDetail"></a>

**`scoutDetail`** · `src/frontend/features/pi/factoryDetail.ts:109-118` · function · ×1 files · ×1 uses

```ts
export function scoutDetail({ concern, questions, state, error, report }: FactoryScout): string
```

A scout: its state, concern and questions, then its report once written.
