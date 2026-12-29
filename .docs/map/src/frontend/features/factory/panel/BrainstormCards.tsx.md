# `src/frontend/features/factory/panel/BrainstormCards.tsx`

Draws the Plans view's idea and plan cards and the editable record pieces that brainstorm documents reuse.

Consumes:
- The overview cards built from the brainstorm answer
- The brainstorm's edits, plan details and document navigation, handed in as actions
- The agent window host, read from context; without one no agent rows show
- The factory refusing an edit based on an older version number (seq) than the item's

Provides:
- One card per idea or plan, and one per fast-lane task
- Record rows, text editors and question answering used by the documents and the Decide inbox
- An answer field, optionally with its own label and a Send button, which "Decided for you" uses for corrections
- An in-place editor does not overwrite a text written while it was open: the save is refused

Invariants:
- An editor keeps the item as it was when opened; if the edited field changed since, it saves on that item's seq so the factory refuses, else on the current item's

Facts:
- After such a refusal every retry is refused too, until the editor is reopened
- A change of the item's other fields does not block a save
- The answer field is not the in-place editor on purpose: that one saves on leaving, which would record a decision when focus merely moves
- An overview card shows its record's title, figures and a plan's tree, not its text: the long texts appear where a document or an open question renders them

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](../../../components/ui/Dialog.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../../../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../../components/ui/Switch.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/features/factory/panel/AgentLine.tsx`](AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`READ_ONLY_HINT`](#interface-READ_ONLY_HINT) | constant | ×3 | ×3 | Shown where the factory can be read but not changed (`BrainstormData.isReadOnly`). | `src/frontend/features/factory/panel/BrainstormCards.tsx:381` |
| [`AnswerField`](#interface-AnswerField) | function | ×2 | ×2 | Enter sends the draft, Esc clears it, leaving keeps it; it clears once `onSend` answers true. Each letter of `choices`… | `src/frontend/features/factory/panel/BrainstormCards.tsx:238-294` |
| [`OUTLINED_BUTTON_CLASS`](#interface-OUTLINED_BUTTON_CLASS) | constant | ×2 | ×2 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:59` |
| [`OverviewActions`](#interface-OverviewActions) | interface | ×2 | ×11 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:33-41` |
| [`ApprovalControls`](#interface-ApprovalControls) | function | ×1 | ×1 | The architect switch and approval button of a plan not started yet; approval fixes the switch. | `src/frontend/features/factory/panel/BrainstormCards.tsx:401-417` |
| [`CardFacts`](#interface-CardFacts) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:375-378` |
| [`DOT_LABEL`](#interface-DOT_LABEL) | constant | ×1 | ×2 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:48-50` |
| [`DocumentLink`](#interface-DocumentLink) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:214-216` |
| [`Dot`](#interface-Dot) | function | ×1 | ×4 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:99-105` |
| [`FAINT_CLASS`](#interface-FAINT_CLASS) | constant | ×1 | ×5 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:57` |
| [`FastLaneCardView`](#interface-FastLaneCardView) | function | ×1 | ×1 | A fast-lane task, drawn like a plan. A coder's question is the supervisor's, so nothing here leads to the Decide inbox. | `src/frontend/features/factory/panel/BrainstormCards.tsx:507-518` |
| [`LinesField`](#interface-LinesField) | function | ×1 | ×3 | A field of several lines as a list, edited in place as one text. | `src/frontend/features/factory/panel/BrainstormCards.tsx:191-212` |
| [`OpenQuestion`](#interface-OpenQuestion) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:296-310` |
| [`OverviewCardView`](#interface-OverviewCardView) | function | ×1 | ×1 | One idea or plan; its title opens its document, its open questions lead to the Decide inbox. | `src/frontend/features/factory/panel/BrainstormCards.tsx:459-504` |
| [`ParkToggle`](#interface-ParkToggle) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:395-398` |
| [`ROW_CLASS`](#interface-ROW_CLASS) | constant | ×1 | ×4 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:52` |
| [`RecordEntry`](#interface-RecordEntry) | type | ×1 | ×5 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:43` |
| [`RecordRow`](#interface-RecordRow) | function | ×1 | ×10 | A record's row, with buttons to rename and delete it on hover; `plan` as in `useRecordEditing`. | `src/frontend/features/factory/panel/BrainstormCards.tsx:142-162` |
| [`RecordTexts`](#interface-RecordTexts) | function | ×1 | ×4 | A record's text fields, edited in place. | `src/frontend/features/factory/panel/BrainstormCards.tsx:182-188` |
| [`RefusalNotice`](#interface-RefusalNotice) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:419-426` |
| [`SpecificationLineView`](#interface-SpecificationLineView) | function | ×1 | ×1 | A line whose title opens the specification's tab in the document of its plan `planId`. | `src/frontend/features/factory/panel/BrainstormCards.tsx:325-338` |
| [`SpecificationStage`](#interface-SpecificationStage) | function | ×1 | ×1 | The stage, which opens the plan's detail once the plan started; nothing without a stage. | `src/frontend/features/factory/panel/BrainstormCards.tsx:313-322` |
| [`TaskLineView`](#interface-TaskLineView) | function | ×1 | ×2 | The task's agents, or the task itself while it has none. | `src/frontend/features/factory/panel/BrainstormCards.tsx:348-356` |
| [`answerQuestion`](#interface-answerQuestion) | function | ×1 | ×1 | Records `answer` to the open question as one decision from the question and its ideas; false for a blank or refused… | `src/frontend/features/factory/panel/BrainstormCards.tsx:227-232` |
| [`recordOf`](#interface-recordOf) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:74-75` |
| [`AgentRows`](#interface-AgentRows) | function | ×0 | ×0 | Nothing where no agent page can open. | `src/frontend/features/factory/panel/BrainstormCards.tsx:341-345` |

<a id="interface-READ_ONLY_HINT"></a>

**`READ_ONLY_HINT`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:381` · constant · ×3 files · ×3 uses

```tsx
export const READ_ONLY_HINT
```

Shown where the factory can be read but not changed (`BrainstormData.isReadOnly`).

<a id="interface-AnswerField"></a>

**`AnswerField`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:238-294` · function · ×2 files · ×2 uses

```tsx
export function AnswerField({ onSend, label = "Answer", hasSendButton = false, choices = [], size = "dense" }: {
  onSend: (answer: string) => Promise<boolean>
  label?: string
  hasSendButton?: boolean
  choices?: readonly string[]
  size?: ControlSize
})
```

Enter sends the draft, Esc clears it, leaving keeps it; it clears once `onSend` answers true.
Each letter of `choices` is a button that sends `(<letter>)`, followed by the draft when there is one.

<a id="interface-OUTLINED_BUTTON_CLASS"></a>

**`OUTLINED_BUTTON_CLASS`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:59` · constant · ×2 files · ×2 uses

```tsx
export const OUTLINED_BUTTON_CLASS
```

<a id="interface-OverviewActions"></a>

**`OverviewActions`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:33-41` · interface · ×2 files · ×11 uses

```tsx
export interface OverviewActions
```

<a id="interface-ApprovalControls"></a>

**`ApprovalControls`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:401-417` · function · ×1 files · ×1 uses

```tsx
export function ApprovalControls({ card, actions }: { card: PlanCard; actions: OverviewActions })
```

The architect switch and approval button of a plan not started yet; approval fixes the switch.

<a id="interface-CardFacts"></a>

**`CardFacts`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:375-378` · function · ×1 files · ×1 uses

```tsx
export function CardFacts({ card }: { card: OverviewCard })
```

<a id="interface-DOT_LABEL"></a>

**`DOT_LABEL`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:48-50` · constant · ×1 files · ×2 uses

```tsx
export const DOT_LABEL: Record<OverviewDot, string>
```

<a id="interface-DocumentLink"></a>

**`DocumentLink`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:214-216` · function · ×1 files · ×2 uses

```tsx
export function DocumentLink({ target, title, actions }: { target: DocumentTarget; title: string; actions: OverviewActions })
```

<a id="interface-Dot"></a>

**`Dot`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:99-105` · function · ×1 files · ×4 uses

```tsx
export function Dot({ dot, className }: { dot: OverviewDot; className?: string })
```

<a id="interface-FAINT_CLASS"></a>

**`FAINT_CLASS`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:57` · constant · ×1 files · ×5 uses

```tsx
export const FAINT_CLASS
```

<a id="interface-FastLaneCardView"></a>

**`FastLaneCardView`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:507-518` · function · ×1 files · ×1 uses

```tsx
export function FastLaneCardView({ card }: { card: FastLaneCard })
```

A fast-lane task, drawn like a plan. A coder's question is the supervisor's, so nothing here leads to the Decide inbox.

<a id="interface-LinesField"></a>

**`LinesField`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:191-212` · function · ×1 files · ×3 uses

```tsx
export function LinesField({ entry, field, label, actions }: { entry: RecordEntry; field: PropertyKey; label: string; actions: OverviewActions })
```

A field of several lines as a list, edited in place as one text.

<a id="interface-OpenQuestion"></a>

**`OpenQuestion`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:296-310` · function · ×1 files · ×2 uses

```tsx
export function OpenQuestion({ line, isWaitingOnOwner, actions }: { line: QuestionLine; isWaitingOnOwner: boolean; actions: OverviewActions })
```

<a id="interface-OverviewCardView"></a>

**`OverviewCardView`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:459-504` · function · ×1 files · ×1 uses

```tsx
export function OverviewCardView({ card, isShown, refusal, onDismissRefusal, actions }: {
  card: OverviewCard
  /** Its document is on screen beside the list. */
  isShown: boolean
  /** The core's message for the card's last failed action; null when none or dismissed. */
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
})
```

One idea or plan; its title opens its document, its open questions lead to the Decide inbox.

<a id="interface-ParkToggle"></a>

**`ParkToggle`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:395-398` · function · ×1 files · ×1 uses

```tsx
export function ParkToggle({ card, actions }: { card: OverviewCard; actions: OverviewActions })
```

<a id="interface-ROW_CLASS"></a>

**`ROW_CLASS`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:52` · constant · ×1 files · ×4 uses

```tsx
export const ROW_CLASS
```

<a id="interface-RecordEntry"></a>

**`RecordEntry`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:43` · type · ×1 files · ×5 uses

```tsx
export type RecordEntry
```

<a id="interface-RecordRow"></a>

**`RecordRow`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:142-162` · function · ×1 files · ×10 uses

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

**`RecordTexts`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:182-188` · function · ×1 files · ×4 uses

```tsx
export function RecordTexts({ entry, actions }: { entry: RecordEntry; actions: OverviewActions })
```

A record's text fields, edited in place.

<a id="interface-RefusalNotice"></a>

**`RefusalNotice`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:419-426` · function · ×1 files · ×1 uses

```tsx
export function RefusalNotice({ refusal, onDismiss }: { refusal: string; onDismiss: () => void })
```

<a id="interface-SpecificationLineView"></a>

**`SpecificationLineView`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:325-338` · function · ×1 files · ×1 uses

```tsx
export function SpecificationLineView({ line, planId, actions }: { line: SpecificationLine; planId: string; actions: OverviewActions })
```

A line whose title opens the specification's tab in the document of its plan `planId`.

<a id="interface-SpecificationStage"></a>

**`SpecificationStage`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:313-322` · function · ×1 files · ×1 uses

```tsx
export function SpecificationStage({ line, actions }: { line: SpecificationLine; actions: OverviewActions })
```

The stage, which opens the plan's detail once the plan started; nothing without a stage.

<a id="interface-TaskLineView"></a>

**`TaskLineView`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:348-356` · function · ×1 files · ×2 uses

```tsx
export function TaskLineView({ task }: { task: TaskLine })
```

The task's agents, or the task itself while it has none.

<a id="interface-answerQuestion"></a>

**`answerQuestion`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:227-232` · function · ×1 files · ×1 uses

```tsx
export function answerQuestion(line: QuestionLine, actions: Pick<OverviewActions, "brainstorm" | "run">, answer: string): Promise<boolean>
```

Records `answer` to the open question as one decision from the question and its ideas; false for a blank or refused answer.

<a id="interface-recordOf"></a>

**`recordOf`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:74-75` · constant · ×1 files · ×1 uses

```tsx
export const recordOf
```

<a id="interface-AgentRows"></a>

**`AgentRows`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:341-345` · function · ×0 files · ×0 uses

```tsx
export function AgentRows({ agents }: { agents: readonly AgentEntry[] })
```

Nothing where no agent page can open.
