# `src/frontend/features/pi/factoryDetail.ts`

Writes the markdown shown in the factory's agent windows: orchestrators, reviewers, plans and scouts

An agent window shows what an agent of the factory did. For agents and plans whose work is structured data, these pure builders turn the factory's answers into readable markdown. The wording is ported from the factory's own text output.

Consumes:
- The factory's orchestrator, wave and plan answers
- A scout's record, typed here because the synced answer types do not include it

Provides:
- Markdown for an orchestrator's contracts, tasks and questions, a wave's reviews, a plan by specification, and a scout's concern and report

Invariants:
- An unknown cost shows the shared unknown mark and never 0

Facts:
- A wave counts whole in every specification it serves, so specification costs need not add up to the plan's cost
- Waves serving no specification are listed in a section of their own at the end of a plan
- The orchestrator and reviewer texts follow the factory package's task detail output but are not generated from it; the reviews here leave out its UI checks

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
