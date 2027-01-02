# `src/frontend/features/factory/panel/planStatus.ts`

What the brainstorm graph says by itself: the looks of a record no work node speaks for, and the entry of an agent's…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LOOK_BY_STATUS`](#interface-LOOK_BY_STATUS) | constant | ×2 | ×5 | Of an idea, and of a goal without a wave. | `src/frontend/features/factory/panel/planStatus.ts:10-15` |
| [`agentEntry`](#interface-agentEntry) | function | ×2 | ×2 | None for a node without its agent's data. | `src/frontend/features/factory/panel/planStatus.ts:18-23` |
| [`RecordStatus`](#interface-RecordStatus) | type | ×1 | ×2 |  | `src/frontend/features/factory/panel/planStatus.ts:7` |

<a id="interface-LOOK_BY_STATUS"></a>

**`LOOK_BY_STATUS`** · `src/frontend/features/factory/panel/planStatus.ts:10-15` · constant · ×2 files · ×5 uses

```ts
export const LOOK_BY_STATUS: Record<RecordStatus, StateLook>
```

Of an idea, and of a goal without a wave.

<a id="interface-agentEntry"></a>

**`agentEntry`** · `src/frontend/features/factory/panel/planStatus.ts:18-23` · function · ×2 files · ×2 uses

```ts
export function agentEntry(node: BrainstormGraphNode): AgentEntry[]
```

None for a node without its agent's data.

<a id="interface-RecordStatus"></a>

**`RecordStatus`** · `src/frontend/features/factory/panel/planStatus.ts:7` · type · ×1 files · ×2 uses

```ts
export type RecordStatus
```
