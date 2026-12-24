# `src/frontend/lib/domain/brainstorm.ts`

Types of a factory brainstorm (ideas, questions, decisions, plans) and the rules for which card fields can be edited

A brainstorm is the agent factory's record of ideas, questions, decisions, plans and specifications before work starts, linked as a graph. The factory publishes its items loosely typed; this file narrows them to the fields the frontend reads and holds what is the app's own: the editable card fields, the plan's store name and the message type of a change notice.

Consumes:
- The factory release's published answer types, taken from the committed copy in `lib/factory-answers`
- The hand-written shape of the plan, wave and task graph (`work`), until a release publishes it

Provides:
- The record fields that the factory answer parser checks brainstorm items against
- The one table of what a card edits: its title field and its text fields

Invariants:
- Only types are imported from the factory package, so the bundle carries nothing of the release
- `from` (parent item ids) links records; only a plan's `after` orders plans
- Every record name must be listed here: one the factory adds fails the type check until it is named

Facts:
- All record fields are optional on an item because older items lack newer fields: readers must default them
- `work` is absent from an older factory's answer: readers need a fallback
- A plan's `after` lines are for writing; links, reasons and fulfilment are read from `work`
- Narrowing an answer is a plain cast without a check; the factory answer parser is what verifies a value
- An absent cache token count means unknown (older factory), not zero
- Points and feedback are reported back by a plan's stores: they are shown, never edited
- A specification with an empty `repo` belongs to the brainstorm's own repository
- `planStore` has no caller in the app, only its own test: the sidebar's `planStore` is an unrelated callback parameter

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/factory.ts`](factory.ts.md)
- [`src/frontend/lib/domain/workGraph.ts`](workGraph.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](../../features/pi/BrainstormCards.tsx.md)
- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](../../features/pi/BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/BrainstormDocument.tsx`](../../features/pi/BrainstormDocument.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/PlanTree.tsx`](../../features/pi/PlanTree.tsx.md)
- [`src/frontend/features/pi/brainstormDocument.ts`](../../features/pi/brainstormDocument.ts.md)
- [`src/frontend/features/pi/brainstormOverview.ts`](../../features/pi/brainstormOverview.ts.md)
- [`src/frontend/features/pi/planTree.ts`](../../features/pi/planTree.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](../../features/pi/useBrainstorm.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../../features/pi/useSessionWaves.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../client/state/factoryReads.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](factoryAnswers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormSpecification`](#interface-BrainstormSpecification) | type | ×5 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:61` |
| [`Brainstorm`](#interface-Brainstorm) | type | ×4 | ×12 | The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens… | `src/frontend/lib/domain/brainstorm.ts:75-80` |
| [`BrainstormItem`](#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones). | `src/frontend/lib/domain/brainstorm.ts:53-56` |
| [`BrainstormDecision`](#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:59` |
| [`BrainstormGraphNode`](#interface-BrainstormGraphNode) | type | ×3 | ×45 |  | `src/frontend/lib/domain/brainstorm.ts:72` |
| [`BrainstormPoint`](#interface-BrainstormPoint) | type | ×3 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:62` |
| [`BrainstormRef`](#interface-BrainstormRef) | type | ×3 | ×3 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:82` |
| [`BrainstormFields`](#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids)… | `src/frontend/lib/domain/brainstorm.ts:34-51` |
| [`BrainstormGraphTokens`](#interface-BrainstormGraphTokens) | type | ×2 | ×2 | A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown). | `src/frontend/lib/domain/brainstorm.ts:71` |
| [`BrainstormIdea`](#interface-BrainstormIdea) | type | ×2 | ×5 |  | `src/frontend/lib/domain/brainstorm.ts:57` |
| [`EditableRecordKind`](#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:23` |
| [`BRAINSTORM_DIFF_TYPE`](#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:88` |
| [`BrainstormPlan`](#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:60` |
| [`BrainstormQuestion`](#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:58` |
| [`DIFF_RECORDS`](#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:93` |
| [`EDITABLE_FIELDS`](#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The one table of what a card edits: its title field and its text fields. | `src/frontend/lib/domain/brainstorm.ts:108-121` |
| [`BrainstormStatus`](#interface-BrainstormStatus) | type | ×0 | ×0 | A graph node's status. "cancelled": a plan whose factory plans had waves, all cancelled, none landed; or a… | `src/frontend/lib/domain/brainstorm.ts:68` |
| [`EditableFields`](#interface-EditableFields) | type | ×0 | ×0 |  | `src/frontend/lib/domain/brainstorm.ts:103` |
| [`EditableText`](#interface-EditableText) | interface | ×0 | ×0 | A text field of a card; `isLines`: a string[] field edited one line per entry. | `src/frontend/lib/domain/brainstorm.ts:102` |
| [`PlanNoteRecord`](#interface-PlanNoteRecord) | type | ×0 | ×0 | Records a plan's stores report back under its plan record: open points of merged waves and the agents' feedback. | `src/frontend/lib/domain/brainstorm.ts:21` |
| [`narrowBrainstorm`](#interface-narrowBrainstorm) | constant | ×0 | ×0 | Reads the answer's items by their record's fields: the factory writes them, the frontend trusts it without checking… | `src/frontend/lib/domain/brainstorm.ts:85` |
| [`planStore`](#interface-planStore) | function | ×0 | ×0 | The plan store `plans.get` knows a brainstorm plan by: `&lt;repo dir>/&lt;plan_name>`, repo dir the last segment of… | `src/frontend/lib/domain/brainstorm.ts:96-99` |

<a id="interface-BrainstormSpecification"></a>

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:61` · type · ×5 files · ×9 uses

```ts
export type BrainstormSpecification
```

<a id="interface-Brainstorm"></a>

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:75-80` · type · ×4 files · ×12 uses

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

<a id="interface-BrainstormDecision"></a>

**`BrainstormDecision`** · `src/frontend/lib/domain/brainstorm.ts:59` · type · ×3 files · ×12 uses

```ts
export type BrainstormDecision
```

<a id="interface-BrainstormGraphNode"></a>

**`BrainstormGraphNode`** · `src/frontend/lib/domain/brainstorm.ts:72` · type · ×3 files · ×45 uses

```ts
export type BrainstormGraphNode
```

<a id="interface-BrainstormPoint"></a>

**`BrainstormPoint`** · `src/frontend/lib/domain/brainstorm.ts:62` · type · ×3 files · ×9 uses

```ts
export type BrainstormPoint
```

<a id="interface-BrainstormRef"></a>

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:82` · type · ×3 files · ×3 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

<a id="interface-BrainstormFields"></a>

**`BrainstormFields`** · `src/frontend/lib/domain/brainstorm.ts:34-51` · interface · ×2 files · ×3 uses

```ts
export interface BrainstormFields extends Record<BrainstormRecordName, object>
```

The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids) links
records, only a plan's `after` orders plans. Extends the record names so a record the factory adds fails the type check until it is named here.

- decision: answers the questions its `from` names
- plan: `factory_plans` non-empty once the plan started; `after` one line per plan it waits for (contract plan-links);
  write it, but read links from `Brainstorm.work`
- specification: `repo` empty = the brainstorm's repo

<a id="interface-BrainstormGraphTokens"></a>

**`BrainstormGraphTokens`** · `src/frontend/lib/domain/brainstorm.ts:71` · type · ×2 files · ×2 uses

```ts
export type BrainstormGraphTokens
```

A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown).

<a id="interface-BrainstormIdea"></a>

**`BrainstormIdea`** · `src/frontend/lib/domain/brainstorm.ts:57` · type · ×2 files · ×5 uses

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

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:88` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

<a id="interface-BrainstormPlan"></a>

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:60` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

<a id="interface-BrainstormQuestion"></a>

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:58` · type · ×1 files · ×1 uses

```ts
export type BrainstormQuestion
```

<a id="interface-DIFF_RECORDS"></a>

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:93` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

<a id="interface-EDITABLE_FIELDS"></a>

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:108-121` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The one table of what a card edits: its title field and its text fields.

<a id="interface-BrainstormStatus"></a>

**`BrainstormStatus`** · `src/frontend/lib/domain/brainstorm.ts:68` · type · ×0 files · ×0 uses

```ts
export type BrainstormStatus
```

A graph node's status. "cancelled": a plan whose factory plans had waves, all cancelled, none landed; or a specification
whose only plan is so.

<a id="interface-EditableFields"></a>

**`EditableFields`** · `src/frontend/lib/domain/brainstorm.ts:103` · type · ×0 files · ×0 uses

```ts
export type EditableFields
```

<a id="interface-EditableText"></a>

**`EditableText`** · `src/frontend/lib/domain/brainstorm.ts:102` · interface · ×0 files · ×0 uses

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

**`narrowBrainstorm`** · `src/frontend/lib/domain/brainstorm.ts:85` · constant · ×0 files · ×0 uses

```ts
export const narrowBrainstorm
```

Reads the answer's items by their record's fields: the factory writes them, the frontend trusts it without checking each item.

<a id="interface-planStore"></a>

**`planStore`** · `src/frontend/lib/domain/brainstorm.ts:96-99` · function · ×0 files · ×0 uses

```ts
export function planStore(ref: BrainstormRef, planName: string): string
```

The plan store `plans.get` knows a brainstorm plan by: `<repo dir>/<plan_name>`, repo dir the last segment of `ref.repo`.
