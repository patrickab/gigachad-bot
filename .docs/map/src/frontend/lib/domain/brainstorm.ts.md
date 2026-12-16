# `src/frontend/lib/domain/brainstorm.ts`

The factory's brainstorm as `brainstorm.get {repo}` and `waves.list`'s `brainstorm` answer it, and what of it is…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/factory.ts`](factory.ts.md)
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
- [`src/frontend/lib/domain/factoryAnswers.ts`](factoryAnswers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormSpecification`](#interface-BrainstormSpecification) | type | ×5 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:54` |
| [`BrainstormItem`](#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones). | `src/frontend/lib/domain/brainstorm.ts:49` |
| [`Brainstorm`](#interface-Brainstorm) | type | ×3 | ×9 | The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens… | `src/frontend/lib/domain/brainstorm.ts:68-71` |
| [`BrainstormDecision`](#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:52` |
| [`BrainstormGraphNode`](#interface-BrainstormGraphNode) | type | ×3 | ×45 |  | `src/frontend/lib/domain/brainstorm.ts:65` |
| [`BrainstormPoint`](#interface-BrainstormPoint) | type | ×3 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:55` |
| [`BrainstormRef`](#interface-BrainstormRef) | type | ×3 | ×3 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:73` |
| [`BrainstormFields`](#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids)… | `src/frontend/lib/domain/brainstorm.ts:31-47` |
| [`BrainstormGraphTokens`](#interface-BrainstormGraphTokens) | type | ×2 | ×2 | A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown). | `src/frontend/lib/domain/brainstorm.ts:64` |
| [`BrainstormIdea`](#interface-BrainstormIdea) | type | ×2 | ×5 |  | `src/frontend/lib/domain/brainstorm.ts:50` |
| [`EditableRecordKind`](#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:21` |
| [`BRAINSTORM_DIFF_TYPE`](#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:79` |
| [`BrainstormPlan`](#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:53` |
| [`BrainstormQuestion`](#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:51` |
| [`DIFF_RECORDS`](#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:84` |
| [`EDITABLE_FIELDS`](#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The one table of what a card edits: its title field and its text fields. | `src/frontend/lib/domain/brainstorm.ts:101-114` |
| [`concernsBrainstorm`](#interface-concernsBrainstorm) | function | ×1 | ×1 | Whether a pi-host `sessions_changed` notice may concern the brainstorm store `store`: a path under `/&lt;store>/run/`, or… | `src/frontend/lib/domain/brainstorm.ts:117-123` |
| [`BrainstormDiffDetails`](#interface-BrainstormDiffDetails) | interface | ×0 | ×0 | `details` of a `brainstorm-diff` message; its content is the rendered text. | `src/frontend/lib/domain/brainstorm.ts:86` |
| [`BrainstormStatus`](#interface-BrainstormStatus) | type | ×0 | ×0 | A graph node's status. "cancelled": a plan whose factory plans had waves, all cancelled, none landed; or a… | `src/frontend/lib/domain/brainstorm.ts:61` |
| [`EditableFields`](#interface-EditableFields) | type | ×0 | ×0 |  | `src/frontend/lib/domain/brainstorm.ts:96` |
| [`EditableText`](#interface-EditableText) | interface | ×0 | ×0 | A text field of a card; `isLines`: a string[] field edited one line per entry. | `src/frontend/lib/domain/brainstorm.ts:95` |
| [`PlanNoteRecord`](#interface-PlanNoteRecord) | type | ×0 | ×0 | Records a plan's stores report back under its plan record: open points of merged waves and the agents' feedback. | `src/frontend/lib/domain/brainstorm.ts:19` |
| [`narrowBrainstorm`](#interface-narrowBrainstorm) | constant | ×0 | ×0 | Reads the answer's items by their record's fields: the factory writes them, the frontend trusts it without checking… | `src/frontend/lib/domain/brainstorm.ts:76` |
| [`planStore`](#interface-planStore) | function | ×0 | ×0 | The plan store `plans.get` knows a brainstorm plan by: `&lt;repo dir>/&lt;plan_name>`, repo dir the last segment of… | `src/frontend/lib/domain/brainstorm.ts:89-92` |

<a id="interface-BrainstormSpecification"></a>

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:54` · type · ×5 files · ×9 uses

```ts
export type BrainstormSpecification
```

<a id="interface-BrainstormItem"></a>

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:49` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones).

<a id="interface-Brainstorm"></a>

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:68-71` · type · ×3 files · ×9 uses

```ts
export type Brainstorm
```

The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens widened.

<a id="interface-BrainstormDecision"></a>

**`BrainstormDecision`** · `src/frontend/lib/domain/brainstorm.ts:52` · type · ×3 files · ×12 uses

```ts
export type BrainstormDecision
```

<a id="interface-BrainstormGraphNode"></a>

**`BrainstormGraphNode`** · `src/frontend/lib/domain/brainstorm.ts:65` · type · ×3 files · ×45 uses

```ts
export type BrainstormGraphNode
```

<a id="interface-BrainstormPoint"></a>

**`BrainstormPoint`** · `src/frontend/lib/domain/brainstorm.ts:55` · type · ×3 files · ×9 uses

```ts
export type BrainstormPoint
```

<a id="interface-BrainstormRef"></a>

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:73` · type · ×3 files · ×3 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

<a id="interface-BrainstormFields"></a>

**`BrainstormFields`** · `src/frontend/lib/domain/brainstorm.ts:31-47` · interface · ×2 files · ×3 uses

```ts
export interface BrainstormFields extends Record<BrainstormRecordName, object>
```

The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids) is the
only link between records. Extends the record names so a record the factory adds fails the type check until it is named here.

- decision: answers the questions its `from` names
- plan: `factory_plans` non-empty once its approval started the plan
- specification: `repo` empty = the brainstorm's repo

<a id="interface-BrainstormGraphTokens"></a>

**`BrainstormGraphTokens`** · `src/frontend/lib/domain/brainstorm.ts:64` · type · ×2 files · ×2 uses

```ts
export type BrainstormGraphTokens
```

A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown).

<a id="interface-BrainstormIdea"></a>

**`BrainstormIdea`** · `src/frontend/lib/domain/brainstorm.ts:50` · type · ×2 files · ×5 uses

```ts
export type BrainstormIdea
```

<a id="interface-EditableRecordKind"></a>

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:21` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

<a id="interface-BRAINSTORM_DIFF_TYPE"></a>

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:79` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

<a id="interface-BrainstormPlan"></a>

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:53` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

<a id="interface-BrainstormQuestion"></a>

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:51` · type · ×1 files · ×1 uses

```ts
export type BrainstormQuestion
```

<a id="interface-DIFF_RECORDS"></a>

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:84` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

<a id="interface-EDITABLE_FIELDS"></a>

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:101-114` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The one table of what a card edits: its title field and its text fields.

<a id="interface-concernsBrainstorm"></a>

**`concernsBrainstorm`** · `src/frontend/lib/domain/brainstorm.ts:117-123` · function · ×1 files · ×1 uses

```ts
export function concernsBrainstorm(event: { type: string; sessionPaths?: unknown }, store: string): boolean
```

Whether a pi-host `sessions_changed` notice may concern the brainstorm store `store`: a path under `/<store>/run/`, or no paths (unknown).

<a id="interface-BrainstormDiffDetails"></a>

**`BrainstormDiffDetails`** · `src/frontend/lib/domain/brainstorm.ts:86` · interface · ×0 files · ×0 uses

```ts
export interface BrainstormDiffDetails
```

`details` of a `brainstorm-diff` message; its content is the rendered text.

<a id="interface-BrainstormStatus"></a>

**`BrainstormStatus`** · `src/frontend/lib/domain/brainstorm.ts:61` · type · ×0 files · ×0 uses

```ts
export type BrainstormStatus
```

A graph node's status. "cancelled": a plan whose factory plans had waves, all cancelled, none landed; or a specification
whose only plan is so.

<a id="interface-EditableFields"></a>

**`EditableFields`** · `src/frontend/lib/domain/brainstorm.ts:96` · type · ×0 files · ×0 uses

```ts
export type EditableFields
```

<a id="interface-EditableText"></a>

**`EditableText`** · `src/frontend/lib/domain/brainstorm.ts:95` · interface · ×0 files · ×0 uses

```ts
export interface EditableText<R extends BrainstormRecordName>
```

A text field of a card; `isLines`: a string[] field edited one line per entry.

<a id="interface-PlanNoteRecord"></a>

**`PlanNoteRecord`** · `src/frontend/lib/domain/brainstorm.ts:19` · type · ×0 files · ×0 uses

```ts
export type PlanNoteRecord
```

Records a plan's stores report back under its plan record: open points of merged waves and the agents' feedback.

<a id="interface-narrowBrainstorm"></a>

**`narrowBrainstorm`** · `src/frontend/lib/domain/brainstorm.ts:76` · constant · ×0 files · ×0 uses

```ts
export const narrowBrainstorm
```

Reads the answer's items by their record's fields: the factory writes them, the frontend trusts it without checking each item.

<a id="interface-planStore"></a>

**`planStore`** · `src/frontend/lib/domain/brainstorm.ts:89-92` · function · ×0 files · ×0 uses

```ts
export function planStore(ref: BrainstormRef, planName: string): string
```

The plan store `plans.get` knows a brainstorm plan by: `<repo dir>/<plan_name>`, repo dir the last segment of `ref.repo`.
