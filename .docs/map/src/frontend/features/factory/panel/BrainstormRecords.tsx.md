# `src/frontend/features/factory/panel/BrainstormRecords.tsx`

The editable pieces of the brainstorm's records that the factory's tree and pages share. An editor never overwrites a…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](../../../components/ui/Dialog.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../../../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../../components/ui/Switch.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/features/factory/panel/AgentLine.tsx`](AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](planGraph/StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planStatus.ts`](planStatus.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/draftStore.ts`](../../../lib/draftStore.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](FactoryTree.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OverviewActions`](#interface-OverviewActions) | interface | ×4 | ×16 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:27-33` |
| [`AnswerField`](#interface-AnswerField) | function | ×2 | ×2 | Enter sends the draft of `draftKey`, Esc clears it, leaving or closing keeps it; it clears once `onSend` answers true.… | `src/frontend/features/factory/panel/BrainstormRecords.tsx:220-277` |
| [`OUTLINED_BUTTON_CLASS`](#interface-OUTLINED_BUTTON_CLASS) | constant | ×2 | ×3 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:45` |
| [`READ_ONLY_HINT`](#interface-READ_ONLY_HINT) | constant | ×2 | ×2 | Shown where the factory can be read but not changed (`BrainstormData.isReadOnly`). | `src/frontend/features/factory/panel/BrainstormRecords.tsx:314` |
| [`RefusalNotice`](#interface-RefusalNotice) | function | ×2 | ×3 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:352-359` |
| [`recordOf`](#interface-recordOf) | constant | ×2 | ×3 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:58-59` |
| [`ApprovalControls`](#interface-ApprovalControls) | function | ×1 | ×1 | The architect switch and approval button of a plan not started yet; approval fixes the switch. | `src/frontend/features/factory/panel/BrainstormRecords.tsx:334-350` |
| [`FAINT_CLASS`](#interface-FAINT_CLASS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:43` |
| [`ItemLink`](#interface-ItemLink) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:191-193` |
| [`LinesField`](#interface-LinesField) | function | ×1 | ×1 | A field of several lines as a list, edited in place as one text. | `src/frontend/features/factory/panel/BrainstormRecords.tsx:168-189` |
| [`OpenQuestion`](#interface-OpenQuestion) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:279-293` |
| [`ParkToggle`](#interface-ParkToggle) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:328-331` |
| [`ROW_CLASS`](#interface-ROW_CLASS) | constant | ×1 | ×2 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:39` |
| [`RecordEntry`](#interface-RecordEntry) | type | ×1 | ×3 |  | `src/frontend/features/factory/panel/BrainstormRecords.tsx:35` |
| [`RecordRow`](#interface-RecordRow) | function | ×1 | ×12 | A record's row, with buttons to rename and delete it on hover; `plan` as in `useRecordEditing`. | `src/frontend/features/factory/panel/BrainstormRecords.tsx:119-139` |
| [`RecordTexts`](#interface-RecordTexts) | function | ×1 | ×4 | A record's text fields, edited in place. | `src/frontend/features/factory/panel/BrainstormRecords.tsx:159-165` |
| [`TaskLineView`](#interface-TaskLineView) | function | ×1 | ×1 | The task's agents, or the task itself while it has none. | `src/frontend/features/factory/panel/BrainstormRecords.tsx:303-311` |
| [`answerDraftKey`](#interface-answerDraftKey) | function | ×1 | ×1 | Where the unsent answer to the question of `line` is kept; null while its repository is unknown, as two number their… | `src/frontend/features/factory/panel/BrainstormRecords.tsx:212-214` |
| [`answerQuestion`](#interface-answerQuestion) | function | ×1 | ×1 | Records `answer` to the open question as one decision from the question and its ideas; false for a blank or refused… | `src/frontend/features/factory/panel/BrainstormRecords.tsx:204-209` |
| [`parkActionOf`](#interface-parkActionOf) | function | ×1 | ×2 | An idea can always be parked or unparked, a plan where the factory offers it. | `src/frontend/features/factory/panel/BrainstormRecords.tsx:317-326` |
| [`useRecordEditing`](#interface-useRecordEditing) | function | ×1 | ×2 | `plan`: the card of a plan's record. | `src/frontend/features/factory/panel/BrainstormRecords.tsx:93-116` |

<a id="interface-OverviewActions"></a>

**`OverviewActions`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:27-33` · interface · ×4 files · ×16 uses

```tsx
export interface OverviewActions
```

<a id="interface-AnswerField"></a>

**`AnswerField`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:220-277` · function · ×2 files · ×2 uses

```tsx
export function AnswerField({ draftKey, onSend, label = "Answer", hasSendButton = false, choices = [] }: {
  /** Null keeps the draft only while the field is shown. */
  draftKey: string | null
  onSend: (answer: string) => Promise<boolean>
  label?: string
  hasSendButton?: boolean
  choices?: readonly string[]
})
```

Enter sends the draft of `draftKey`, Esc clears it, leaving or closing keeps it; it clears once `onSend` answers true.
Each letter of `choices` is a button that sends `(<letter>)`, followed by the draft when there is one.

<a id="interface-OUTLINED_BUTTON_CLASS"></a>

**`OUTLINED_BUTTON_CLASS`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:45` · constant · ×2 files · ×3 uses

```tsx
export const OUTLINED_BUTTON_CLASS
```

<a id="interface-READ_ONLY_HINT"></a>

**`READ_ONLY_HINT`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:314` · constant · ×2 files · ×2 uses

```tsx
export const READ_ONLY_HINT
```

Shown where the factory can be read but not changed (`BrainstormData.isReadOnly`).

<a id="interface-RefusalNotice"></a>

**`RefusalNotice`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:352-359` · function · ×2 files · ×3 uses

```tsx
export function RefusalNotice({ refusal, onDismiss }: { refusal: string; onDismiss: () => void })
```

<a id="interface-recordOf"></a>

**`recordOf`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:58-59` · constant · ×2 files · ×3 uses

```tsx
export const recordOf
```

<a id="interface-ApprovalControls"></a>

**`ApprovalControls`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:334-350` · function · ×1 files · ×1 uses

```tsx
export function ApprovalControls({ card, actions }: { card: PlanCard; actions: OverviewActions })
```

The architect switch and approval button of a plan not started yet; approval fixes the switch.

<a id="interface-FAINT_CLASS"></a>

**`FAINT_CLASS`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:43` · constant · ×1 files · ×1 uses

```tsx
export const FAINT_CLASS
```

<a id="interface-ItemLink"></a>

**`ItemLink`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:191-193` · function · ×1 files · ×2 uses

```tsx
export function ItemLink({ id, title, actions }: { id: string; title: string; actions: OverviewActions })
```

<a id="interface-LinesField"></a>

**`LinesField`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:168-189` · function · ×1 files · ×1 uses

```tsx
export function LinesField({ entry, field, label, actions }: { entry: RecordEntry; field: PropertyKey; label: string; actions: OverviewActions })
```

A field of several lines as a list, edited in place as one text.

<a id="interface-OpenQuestion"></a>

**`OpenQuestion`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:279-293` · function · ×1 files · ×2 uses

```tsx
export function OpenQuestion({ line, isWaitingOnOwner, actions }: { line: QuestionLine; isWaitingOnOwner: boolean; actions: OverviewActions })
```

<a id="interface-ParkToggle"></a>

**`ParkToggle`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:328-331` · function · ×1 files · ×1 uses

```tsx
export function ParkToggle({ card, actions }: { card: OverviewCard; actions: OverviewActions })
```

<a id="interface-ROW_CLASS"></a>

**`ROW_CLASS`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:39` · constant · ×1 files · ×2 uses

```tsx
export const ROW_CLASS
```

<a id="interface-RecordEntry"></a>

**`RecordEntry`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:35` · type · ×1 files · ×3 uses

```tsx
export type RecordEntry
```

<a id="interface-RecordRow"></a>

**`RecordRow`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:119-139` · function · ×1 files · ×12 uses

```tsx
export function RecordRow({ entry, plan, actions, extraButtons, className, children }: {
  entry: RecordEntry
  plan?: PlanCard
  actions: OverviewActions
  extraButtons?: ReactNode
  className?: string
  children: ReactNode
})
```

A record's row, with buttons to rename and delete it on hover; `plan` as in `useRecordEditing`.

<a id="interface-RecordTexts"></a>

**`RecordTexts`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:159-165` · function · ×1 files · ×4 uses

```tsx
export function RecordTexts({ entry, actions }: { entry: RecordEntry; actions: OverviewActions })
```

A record's text fields, edited in place.

<a id="interface-TaskLineView"></a>

**`TaskLineView`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:303-311` · function · ×1 files · ×1 uses

```tsx
export function TaskLineView({ task }: { task: TaskLine })
```

The task's agents, or the task itself while it has none.

<a id="interface-answerDraftKey"></a>

**`answerDraftKey`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:212-214` · function · ×1 files · ×1 uses

```tsx
export function answerDraftKey(line: QuestionLine, { brainstorm }: BrainstormData): string | null
```

Where the unsent answer to the question of `line` is kept; null while its repository is unknown, as two number their questions alike.

<a id="interface-answerQuestion"></a>

**`answerQuestion`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:204-209` · function · ×1 files · ×1 uses

```tsx
export function answerQuestion(line: QuestionLine, actions: Pick<OverviewActions, "brainstorm" | "run">, answer: string): Promise<boolean>
```

Records `answer` to the open question as one decision from the question and its ideas; false for a blank or refused answer.

<a id="interface-parkActionOf"></a>

**`parkActionOf`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:317-326` · function · ×1 files · ×2 uses

```tsx
export function parkActionOf(card: OverviewCard, actions: OverviewActions): RowAction | null
```

An idea can always be parked or unparked, a plan where the factory offers it.

<a id="interface-useRecordEditing"></a>

**`useRecordEditing`** · `src/frontend/features/factory/panel/BrainstormRecords.tsx:93-116` · function · ×1 files · ×2 uses

```tsx
export function useRecordEditing(entry: RecordEntry, actions: OverviewActions, plan?: PlanCard): RecordEditing
```

`plan`: the card of a plan's record.
