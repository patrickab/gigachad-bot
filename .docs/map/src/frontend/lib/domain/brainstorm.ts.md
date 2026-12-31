# `src/frontend/lib/domain/brainstorm.ts`

Types of a factory brainstorm (ideas, questions, decisions, plans) and the rules for which card fields can be edited

A brainstorm is the agent factory's record of ideas, questions, decisions, plans and specifications before work starts, linked as a graph. The factory publishes its items loosely typed; this file narrows them to the fields the frontend reads and holds the app's own editable card fields.

Consumes:
- The factory release's published answer types

Provides:
- The record fields that the factory answer parser checks brainstorm items against
- The one table of what a card edits: its title field and its text fields

Invariants:
- Only types are imported from the factory package
- Every record name must be listed: one the factory adds fails the type check until named

Facts:
- All record fields are optional on an item because an item written before a field existed lacks it
- A question has title and text but no field for answer options
- The narrowed `Brainstorm` is a type only; the factory answer parser is what verifies a value
- Points and feedback are shown, never edited

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../features/factory/panel/BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../features/factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../../features/factory/panel/FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../../features/factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../features/factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../../features/factory/panel/brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](../../features/factory/panel/planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/planTree.ts`](../../features/factory/panel/planTree.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../../features/factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](../../features/factory/panel/usePlanPages.ts.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../../features/factory/panel/useSessionWaves.ts.md)
- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](../../features/pi/BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/factory/FactoryCompanion.tsx`](../../features/pi/factory/FactoryCompanion.tsx.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](../../features/pi/factory/factoryPaths.ts.md)
- [`src/frontend/features/pi/session-page/OpenDecisions.tsx`](../../features/pi/session-page/OpenDecisions.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../../features/pi/session-page/SessionOverview.tsx.md)
- [`src/frontend/lib/client/state/brainstormReader.ts`](../client/state/brainstormReader.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](factoryAnswers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormRef`](#interface-BrainstormRef) | type | ×11 | ×12 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:68` |
| [`Brainstorm`](#interface-Brainstorm) | type | ×6 | ×22 | The `brainstorm.get` answer, also part of `waves.list`. | `src/frontend/lib/domain/brainstorm.ts:55-59` |
| [`BrainstormGraphNode`](#interface-BrainstormGraphNode) | type | ×5 | ×52 |  | `src/frontend/lib/domain/brainstorm.ts:52` |
| [`BrainstormSpecification`](#interface-BrainstormSpecification) | type | ×5 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:48` |
| [`BrainstormItem`](#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`. Record fields are optional: an item written before a field existed lacks it. | `src/frontend/lib/domain/brainstorm.ts:40-43` |
| [`BrainstormPoint`](#interface-BrainstormPoint) | type | ×4 | ×13 |  | `src/frontend/lib/domain/brainstorm.ts:49` |
| [`BrainstormDecision`](#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:46` |
| [`BrainstormDetails`](#interface-BrainstormDetails) | type | ×2 | ×4 | The `brainstorm.details` answer: loads the parts that `settledPlans` names. | `src/frontend/lib/domain/brainstorm.ts:66` |
| [`BrainstormFields`](#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record the frontend reads. `from` holds the ids of parent items; only links between specifications order… | `src/frontend/lib/domain/brainstorm.ts:21-38` |
| [`BrainstormIdea`](#interface-BrainstormIdea) | type | ×2 | ×2 |  | `src/frontend/lib/domain/brainstorm.ts:44` |
| [`EditableRecordKind`](#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:12` |
| [`BRAINSTORM_DIFF_TYPE`](#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:71` |
| [`BrainstormFeedback`](#interface-BrainstormFeedback) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:50` |
| [`BrainstormPlan`](#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:47` |
| [`BrainstormPlanPart`](#interface-BrainstormPlanPart) | type | ×1 | ×1 | What hangs under one ended plan. | `src/frontend/lib/domain/brainstorm.ts:61-64` |
| [`BrainstormQuestion`](#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:45` |
| [`DIFF_RECORDS`](#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:76` |
| [`EDITABLE_FIELDS`](#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The title field and text fields a card edits, per record. | `src/frontend/lib/domain/brainstorm.ts:85-98` |
| [`EditableFields`](#interface-EditableFields) | type | ×0 | ×0 |  | `src/frontend/lib/domain/brainstorm.ts:80` |
| [`EditableText`](#interface-EditableText) | interface | ×0 | ×0 | A text field of a card; `isLines`: a string[] field edited one line per entry. | `src/frontend/lib/domain/brainstorm.ts:79` |
| [`PlanNoteRecord`](#interface-PlanNoteRecord) | type | ×0 | ×0 | Records reported back under a plan: open points of merged waves and the agents' feedback. | `src/frontend/lib/domain/brainstorm.ts:10` |

<a id="interface-BrainstormRef"></a>

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:68` · type · ×11 files · ×12 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

<a id="interface-Brainstorm"></a>

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:55-59` · type · ×6 files · ×22 uses

```ts
export type Brainstorm
```

The `brainstorm.get` answer, also part of `waves.list`.

<a id="interface-BrainstormGraphNode"></a>

**`BrainstormGraphNode`** · `src/frontend/lib/domain/brainstorm.ts:52` · type · ×5 files · ×52 uses

```ts
export type BrainstormGraphNode
```

<a id="interface-BrainstormSpecification"></a>

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:48` · type · ×5 files · ×9 uses

```ts
export type BrainstormSpecification
```

<a id="interface-BrainstormItem"></a>

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:40-43` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`. Record fields are optional: an item written before a field existed lacks it.

<a id="interface-BrainstormPoint"></a>

**`BrainstormPoint`** · `src/frontend/lib/domain/brainstorm.ts:49` · type · ×4 files · ×13 uses

```ts
export type BrainstormPoint
```

<a id="interface-BrainstormDecision"></a>

**`BrainstormDecision`** · `src/frontend/lib/domain/brainstorm.ts:46` · type · ×3 files · ×12 uses

```ts
export type BrainstormDecision
```

<a id="interface-BrainstormDetails"></a>

**`BrainstormDetails`** · `src/frontend/lib/domain/brainstorm.ts:66` · type · ×2 files · ×4 uses

```ts
export type BrainstormDetails
```

The `brainstorm.details` answer: loads the parts that `settledPlans` names.

<a id="interface-BrainstormFields"></a>

**`BrainstormFields`** · `src/frontend/lib/domain/brainstorm.ts:21-38` · interface · ×2 files · ×3 uses

```ts
export interface BrainstormFields extends Record<BrainstormRecordName, object>
```

The fields per record the frontend reads. `from` holds the ids of parent items; only links between specifications order plans.

- decision: answers the questions its `from` names
- plan: `factory_plans` is non-empty once the plan started
- specification: an empty `repo` is the brainstorm's repo; what it waits for is in `Brainstorm.work`

<a id="interface-BrainstormIdea"></a>

**`BrainstormIdea`** · `src/frontend/lib/domain/brainstorm.ts:44` · type · ×2 files · ×2 uses

```ts
export type BrainstormIdea
```

<a id="interface-EditableRecordKind"></a>

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:12` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

<a id="interface-BRAINSTORM_DIFF_TYPE"></a>

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:71` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

<a id="interface-BrainstormFeedback"></a>

**`BrainstormFeedback`** · `src/frontend/lib/domain/brainstorm.ts:50` · type · ×1 files · ×1 uses

```ts
export type BrainstormFeedback
```

<a id="interface-BrainstormPlan"></a>

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:47` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

<a id="interface-BrainstormPlanPart"></a>

**`BrainstormPlanPart`** · `src/frontend/lib/domain/brainstorm.ts:61-64` · type · ×1 files · ×1 uses

```ts
export type BrainstormPlanPart
```

What hangs under one ended plan.

<a id="interface-BrainstormQuestion"></a>

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:45` · type · ×1 files · ×1 uses

```ts
export type BrainstormQuestion
```

<a id="interface-DIFF_RECORDS"></a>

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:76` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

<a id="interface-EDITABLE_FIELDS"></a>

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:85-98` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The title field and text fields a card edits, per record.

<a id="interface-EditableFields"></a>

**`EditableFields`** · `src/frontend/lib/domain/brainstorm.ts:80` · type · ×0 files · ×0 uses

```ts
export type EditableFields
```

<a id="interface-EditableText"></a>

**`EditableText`** · `src/frontend/lib/domain/brainstorm.ts:79` · interface · ×0 files · ×0 uses

```ts
export interface EditableText<R extends BrainstormRecordName>
```

A text field of a card; `isLines`: a string[] field edited one line per entry.

<a id="interface-PlanNoteRecord"></a>

**`PlanNoteRecord`** · `src/frontend/lib/domain/brainstorm.ts:10` · type · ×0 files · ×0 uses

```ts
export type PlanNoteRecord
```

Records reported back under a plan: open points of merged waves and the agents' feedback.
