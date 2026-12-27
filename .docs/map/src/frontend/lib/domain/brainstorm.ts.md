# `src/frontend/lib/domain/brainstorm.ts`

Types of a factory brainstorm (ideas, questions, decisions, plans) and the rules for which card fields can be edited

A brainstorm is the agent factory's record of ideas, questions, decisions, plans and specifications before work starts, linked as a graph. The factory publishes its items loosely typed; this file narrows them to the fields the frontend reads and holds what is the app's own: the editable card fields, the plan's store name and the message type of a change notice.

Consumes:
- The factory release's published answer types, taken from the committed copy in `lib/factory-answers`
- The hand-written shape of the plan, wave and task graph (`work`), until a release publishes it

Provides:
- The record fields that the factory answer parser checks brainstorm items against
- The one table of what a card edits: its title field and its text fields
- The narrowed answer that holds what hangs under ended plans and the long texts, for a reader of slim answers

Invariants:
- Only types are imported from the factory package, so the bundle carries nothing of the release
- `from` (parent item ids) links records; only links between specifications order plans
- Every record name must be listed here: one the factory adds fails the type check until it is named

Facts:
- All record fields are optional on an item because older items lack newer fields: readers must default them
- `work` is absent from an older factory's answer: readers need a fallback
- A plan's `after` is a leftover of older factories; a specification's `after` is not typed here: links, reasons and fulfilment are read from `work`
- Narrowing an answer is a plain cast without a check; the factory answer parser is what verifies a value
- An absent cache token count means unknown (older factory), not zero
- Points and feedback are reported back by a plan's stores: they are shown, never edited
- A specification with an empty `repo` belongs to the brainstorm's own repository
- `planStore` has no caller in the app, only its own test: the sidebar's `planStore` is an unrelated callback parameter
- `settledPlans` and `unloadedTextIds` are absent from a whole answer; `unloadedTextIds` is the reader's own and never part of an answer

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/factory.ts`](factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../features/factory/panel/BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../features/factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../features/factory/panel/brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../../features/factory/panel/brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](../../features/factory/panel/planGraph/PlanGraph.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](../../features/factory/panel/planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/planTree.ts`](../../features/factory/panel/planTree.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../../features/factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../../features/factory/panel/useSessionWaves.ts.md)
- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](../../features/pi/BrainstormDiffNotice.tsx.md)
- [`src/frontend/lib/client/state/brainstormReader.ts`](../client/state/brainstormReader.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](factoryAnswers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormGraphNode`](#interface-BrainstormGraphNode) | type | ×5 | ×53 |  | `src/frontend/lib/domain/brainstorm.ts:73` |
| [`BrainstormSpecification`](#interface-BrainstormSpecification) | type | ×5 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:61` |
| [`Brainstorm`](#interface-Brainstorm) | type | ×4 | ×20 | The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens… | `src/frontend/lib/domain/brainstorm.ts:76-85` |
| [`BrainstormItem`](#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones). | `src/frontend/lib/domain/brainstorm.ts:53-56` |
| [`BrainstormPoint`](#interface-BrainstormPoint) | type | ×4 | ×13 |  | `src/frontend/lib/domain/brainstorm.ts:62` |
| [`BrainstormDecision`](#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:59` |
| [`BrainstormRef`](#interface-BrainstormRef) | type | ×3 | ×3 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:95` |
| [`BrainstormDetails`](#interface-BrainstormDetails) | type | ×2 | ×3 | The factory's `brainstorm.details` answer with its parts narrowed. | `src/frontend/lib/domain/brainstorm.ts:93` |
| [`BrainstormFields`](#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids)… | `src/frontend/lib/domain/brainstorm.ts:34-51` |
| [`BrainstormGraphTokens`](#interface-BrainstormGraphTokens) | type | ×2 | ×2 | A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown). | `src/frontend/lib/domain/brainstorm.ts:72` |
| [`BrainstormIdea`](#interface-BrainstormIdea) | type | ×2 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:57` |
| [`EditableRecordKind`](#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:23` |
| [`BRAINSTORM_DIFF_TYPE`](#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:101` |
| [`BrainstormFeedback`](#interface-BrainstormFeedback) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:63` |
| [`BrainstormPlan`](#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:60` |
| [`BrainstormPlanPart`](#interface-BrainstormPlanPart) | type | ×1 | ×2 | What hangs under one ended plan, narrowed like `Brainstorm`. | `src/frontend/lib/domain/brainstorm.ts:87-91` |
| [`BrainstormQuestion`](#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:58` |
| [`DIFF_RECORDS`](#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:106` |
| [`EDITABLE_FIELDS`](#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The one table of what a card edits: its title field and its text fields. | `src/frontend/lib/domain/brainstorm.ts:115-128` |
| [`BrainstormStatus`](#interface-BrainstormStatus) | type | ×0 | ×0 | A graph node's status. "cancelled": a plan whose factory plans had waves, all cancelled, none landed; or a… | `src/frontend/lib/domain/brainstorm.ts:69` |
| [`EditableFields`](#interface-EditableFields) | type | ×0 | ×0 |  | `src/frontend/lib/domain/brainstorm.ts:110` |
| [`EditableText`](#interface-EditableText) | interface | ×0 | ×0 | A text field of a card; `isLines`: a string[] field edited one line per entry. | `src/frontend/lib/domain/brainstorm.ts:109` |
| [`PlanNoteRecord`](#interface-PlanNoteRecord) | type | ×0 | ×0 | Records a plan's stores report back under its plan record: open points of merged waves and the agents' feedback. | `src/frontend/lib/domain/brainstorm.ts:21` |
| [`narrowBrainstorm`](#interface-narrowBrainstorm) | constant | ×0 | ×0 | Reads the answer's items by their record's fields: the factory writes them, the frontend trusts it without checking… | `src/frontend/lib/domain/brainstorm.ts:98` |

<a id="interface-BrainstormGraphNode"></a>

**`BrainstormGraphNode`** · `src/frontend/lib/domain/brainstorm.ts:73` · type · ×5 files · ×53 uses

```ts
export type BrainstormGraphNode
```

<a id="interface-BrainstormSpecification"></a>

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:61` · type · ×5 files · ×9 uses

```ts
export type BrainstormSpecification
```

<a id="interface-Brainstorm"></a>

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:76-85` · type · ×4 files · ×20 uses

```ts
export type Brainstorm
```

The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens widened.

<a id="interface-BrainstormItem"></a>

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:53-56` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones).

<a id="interface-BrainstormPoint"></a>

**`BrainstormPoint`** · `src/frontend/lib/domain/brainstorm.ts:62` · type · ×4 files · ×13 uses

```ts
export type BrainstormPoint
```

<a id="interface-BrainstormDecision"></a>

**`BrainstormDecision`** · `src/frontend/lib/domain/brainstorm.ts:59` · type · ×3 files · ×12 uses

```ts
export type BrainstormDecision
```

<a id="interface-BrainstormRef"></a>

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:95` · type · ×3 files · ×3 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

<a id="interface-BrainstormDetails"></a>

**`BrainstormDetails`** · `src/frontend/lib/domain/brainstorm.ts:93` · type · ×2 files · ×3 uses

```ts
export type BrainstormDetails
```

The factory's `brainstorm.details` answer with its parts narrowed.

<a id="interface-BrainstormFields"></a>

**`BrainstormFields`** · `src/frontend/lib/domain/brainstorm.ts:34-51` · interface · ×2 files · ×3 uses

```ts
export interface BrainstormFields extends Record<BrainstormRecordName, object>
```

The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids) links
records, only links between specifications order plans. Extends the record names so a record the factory adds fails the type check until it is named here.

- decision: answers the questions its `from` names
- plan: `factory_plans` non-empty once the plan started; its `after` is a leftover of older factories
- specification: `repo` empty = the brainstorm's repo; the factory's `after` lines name the specifications it waits
  for, read them as links from `Brainstorm.work`

<a id="interface-BrainstormGraphTokens"></a>

**`BrainstormGraphTokens`** · `src/frontend/lib/domain/brainstorm.ts:72` · type · ×2 files · ×2 uses

```ts
export type BrainstormGraphTokens
```

A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown).

<a id="interface-BrainstormIdea"></a>

**`BrainstormIdea`** · `src/frontend/lib/domain/brainstorm.ts:57` · type · ×2 files · ×4 uses

```ts
export type BrainstormIdea
```

<a id="interface-EditableRecordKind"></a>

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:23` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

<a id="interface-BRAINSTORM_DIFF_TYPE"></a>

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:101` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

<a id="interface-BrainstormFeedback"></a>

**`BrainstormFeedback`** · `src/frontend/lib/domain/brainstorm.ts:63` · type · ×1 files · ×1 uses

```ts
export type BrainstormFeedback
```

<a id="interface-BrainstormPlan"></a>

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:60` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

<a id="interface-BrainstormPlanPart"></a>

**`BrainstormPlanPart`** · `src/frontend/lib/domain/brainstorm.ts:87-91` · type · ×1 files · ×2 uses

```ts
export type BrainstormPlanPart
```

What hangs under one ended plan, narrowed like `Brainstorm`.

<a id="interface-BrainstormQuestion"></a>

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:58` · type · ×1 files · ×1 uses

```ts
export type BrainstormQuestion
```

<a id="interface-DIFF_RECORDS"></a>

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:106` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

<a id="interface-EDITABLE_FIELDS"></a>

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:115-128` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The one table of what a card edits: its title field and its text fields.

<a id="interface-BrainstormStatus"></a>

**`BrainstormStatus`** · `src/frontend/lib/domain/brainstorm.ts:69` · type · ×0 files · ×0 uses

```ts
export type BrainstormStatus
```

A graph node's status. "cancelled": a plan whose factory plans had waves, all cancelled, none landed; or a specification
whose only plan is so.

<a id="interface-EditableFields"></a>

**`EditableFields`** · `src/frontend/lib/domain/brainstorm.ts:110` · type · ×0 files · ×0 uses

```ts
export type EditableFields
```

<a id="interface-EditableText"></a>

**`EditableText`** · `src/frontend/lib/domain/brainstorm.ts:109` · interface · ×0 files · ×0 uses

```ts
export interface EditableText<R extends BrainstormRecordName>
```

A text field of a card; `isLines`: a string[] field edited one line per entry.

<a id="interface-PlanNoteRecord"></a>

**`PlanNoteRecord`** · `src/frontend/lib/domain/brainstorm.ts:21` · type · ×0 files · ×0 uses

```ts
export type PlanNoteRecord
```

Records a plan's stores report back under its plan record: open points of merged waves and the agents' feedback.

<a id="interface-narrowBrainstorm"></a>

**`narrowBrainstorm`** · `src/frontend/lib/domain/brainstorm.ts:98` · constant · ×0 files · ×0 uses

```ts
export const narrowBrainstorm
```

Reads the answer's items by their record's fields: the factory writes them, the frontend trusts it without checking each item.
