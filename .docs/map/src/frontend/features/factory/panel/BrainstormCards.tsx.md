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
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`READ_ONLY_HINT`](#interface-READ_ONLY_HINT) | constant | ×3 | ×3 | Shown where the factory can be read but not changed (`BrainstormData.isReadOnly`). | `src/frontend/features/factory/panel/BrainstormCards.tsx:367` |
| [`OverviewActions`](#interface-OverviewActions) | interface | ×2 | ×11 | What a card reaches: the brainstorm and its edits, `run` (shows a failed edit on this card, answers success), plan… | `src/frontend/features/factory/panel/BrainstormCards.tsx:56-64` |
| [`AnswerField`](#interface-AnswerField) | function | ×1 | ×1 | An answer field: Enter sends the draft, Esc clears it, leaving keeps it; the draft clears once `onSend` answers true.… | `src/frontend/features/factory/panel/BrainstormCards.tsx:237-278` |
| [`ApprovalControls`](#interface-ApprovalControls) | function | ×1 | ×1 | A not yet started plan's architect switch and approval button; the architect is read at the start, so approval fixes it. | `src/frontend/features/factory/panel/BrainstormCards.tsx:387-403` |
| [`CardFacts`](#interface-CardFacts) | function | ×1 | ×1 | A card's numbers: an idea's decided and open counts, a plan's progress, open points and cost. | `src/frontend/features/factory/panel/BrainstormCards.tsx:361-364` |
| [`DOT_LABEL`](#interface-DOT_LABEL) | constant | ×1 | ×2 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:72-74` |
| [`DocumentLink`](#interface-DocumentLink) | function | ×1 | ×2 | A link to the document `target`. | `src/frontend/features/factory/panel/BrainstormCards.tsx:213-215` |
| [`Dot`](#interface-Dot) | function | ×1 | ×4 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:121-127` |
| [`FAINT_CLASS`](#interface-FAINT_CLASS) | constant | ×1 | ×5 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:81` |
| [`FastLaneCardView`](#interface-FastLaneCardView) | function | ×1 | ×1 | A fast-lane task's card, like a plan card: its title with "fast lane", state and cost, then its task as a one-agent… | `src/frontend/features/factory/panel/BrainstormCards.tsx:496-507` |
| [`LinesField`](#interface-LinesField) | function | ×1 | ×3 | A lines field (a specification's today, requirements, constraints) as a list; its Edit button edits it in place with a… | `src/frontend/features/factory/panel/BrainstormCards.tsx:189-210` |
| [`OpenQuestion`](#interface-OpenQuestion) | function | ×1 | ×2 | An open question: its title, full text and answer field, always shown, since it waits on the owner. | `src/frontend/features/factory/panel/BrainstormCards.tsx:281-295` |
| [`OverviewCardView`](#interface-OverviewCardView) | function | ×1 | ×1 | One idea or plan: its title row (the title opens its document; a plan's is its tree's root row), an unstarted plan's… | `src/frontend/features/factory/panel/BrainstormCards.tsx:449-492` |
| [`ParkToggle`](#interface-ParkToggle) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:381-384` |
| [`ROW_CLASS`](#interface-ROW_CLASS) | constant | ×1 | ×4 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:76` |
| [`RecordEntry`](#interface-RecordEntry) | type | ×1 | ×5 | A record a card, document or line edits. | `src/frontend/features/factory/panel/BrainstormCards.tsx:67` |
| [`RecordRow`](#interface-RecordRow) | function | ×1 | ×10 | A record's row with its hover buttons (`extraButtons` first, then rename and delete). | `src/frontend/features/factory/panel/BrainstormCards.tsx:141-160` |
| [`RecordTexts`](#interface-RecordTexts) | function | ×1 | ×4 | A record's text fields, edited in place; a specification's carry their labels (Today, Requirements, Constraints). | `src/frontend/features/factory/panel/BrainstormCards.tsx:180-186` |
| [`RefusalNotice`](#interface-RefusalNotice) | function | ×1 | ×1 | The core's message for a card's last failed action, with a Dismiss. | `src/frontend/features/factory/panel/BrainstormCards.tsx:406-413` |
| [`SpecificationLineView`](#interface-SpecificationLineView) | function | ×1 | ×1 | A specification line: dot, title (opening the plan `planId`'s document on its tab), stage and repository. | `src/frontend/features/factory/panel/BrainstormCards.tsx:310-323` |
| [`SpecificationStage`](#interface-SpecificationStage) | function | ×1 | ×1 | A specification's stage: a button to the plan detail once the plan started, plain text before; nothing without a stage. | `src/frontend/features/factory/panel/BrainstormCards.tsx:298-307` |
| [`TaskLineView`](#interface-TaskLineView) | function | ×1 | ×2 | A task: its agents' rows; its dot and title while it has none. | `src/frontend/features/factory/panel/BrainstormCards.tsx:333-341` |
| [`answerQuestion`](#interface-answerQuestion) | function | ×1 | ×1 | Records `answer` to the open question as one decision from the question and its ideas; false for a blank or refused… | `src/frontend/features/factory/panel/BrainstormCards.tsx:226-231` |
| [`recordOf`](#interface-recordOf) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:97-98` |
| [`AgentRows`](#interface-AgentRows) | function | ×0 | ×0 | One AgentLine per agent, each opening its window; nothing without a window host. | `src/frontend/features/factory/panel/BrainstormCards.tsx:326-330` |

<a id="interface-READ_ONLY_HINT"></a>

**`READ_ONLY_HINT`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:367` · constant · ×3 files · ×3 uses

```tsx
export const READ_ONLY_HINT
```

Shown where the factory can be read but not changed (`BrainstormData.isReadOnly`).

<a id="interface-OverviewActions"></a>

**`OverviewActions`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:56-64` · interface · ×2 files · ×11 uses

```tsx
export interface OverviewActions
```

What a card reaches: the brainstorm and its edits, `run` (shows a failed edit on this card, answers success), plan details, documents.

<a id="interface-AnswerField"></a>

**`AnswerField`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:237-278` · function · ×1 files · ×1 uses

```tsx
export function AnswerField({ onSend, choices = [] }: { onSend: (answer: string) => Promise<boolean>; choices?: readonly string[] })
```

An answer field: Enter sends the draft, Esc clears it, leaving keeps it; the draft clears once `onSend` answers true.
`choices`: option letters drawn as one-click buttons sending `(<letter>)`, followed by the draft when there is one.

<a id="interface-ApprovalControls"></a>

**`ApprovalControls`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:387-403` · function · ×1 files · ×1 uses

```tsx
export function ApprovalControls({ card, actions }: { card: PlanCard; actions: OverviewActions })
```

A not yet started plan's architect switch and approval button; the architect is read at the start, so approval fixes it.

<a id="interface-CardFacts"></a>

**`CardFacts`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:361-364` · function · ×1 files · ×1 uses

```tsx
export function CardFacts({ card }: { card: OverviewCard })
```

A card's numbers: an idea's decided and open counts, a plan's progress, open points and cost.

<a id="interface-DOT_LABEL"></a>

**`DOT_LABEL`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:72-74` · constant · ×1 files · ×2 uses

```tsx
export const DOT_LABEL: Record<OverviewDot, string>
```

<a id="interface-DocumentLink"></a>

**`DocumentLink`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:213-215` · function · ×1 files · ×2 uses

```tsx
export function DocumentLink({ target, title, actions }: { target: DocumentTarget; title: string; actions: OverviewActions })
```

A link to the document `target`.

<a id="interface-Dot"></a>

**`Dot`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:121-127` · function · ×1 files · ×4 uses

```tsx
export function Dot({ dot, className }: { dot: OverviewDot; className?: string })
```

<a id="interface-FAINT_CLASS"></a>

**`FAINT_CLASS`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:81` · constant · ×1 files · ×5 uses

```tsx
export const FAINT_CLASS
```

<a id="interface-FastLaneCardView"></a>

**`FastLaneCardView`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:496-507` · function · ×1 files · ×1 uses

```tsx
export function FastLaneCardView({ card }: { card: FastLaneCard })
```

A fast-lane task's card, like a plan card: its title with "fast lane", state and cost, then its task as a one-agent tree (the
coder's row, same columns). A coder's question is the supervisor's, so the card links to no Decide row.

<a id="interface-LinesField"></a>

**`LinesField`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:189-210` · function · ×1 files · ×3 uses

```tsx
export function LinesField({ entry, field, label, actions }: { entry: RecordEntry; field: PropertyKey; label: string; actions: OverviewActions })
```

A lines field (a specification's today, requirements, constraints) as a list; its Edit button edits it in place with a reason.

<a id="interface-OpenQuestion"></a>

**`OpenQuestion`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:281-295` · function · ×1 files · ×2 uses

```tsx
export function OpenQuestion({ line, isWaitingOnOwner, actions }: { line: QuestionLine; isWaitingOnOwner: boolean; actions: OverviewActions })
```

An open question: its title, full text and answer field, always shown, since it waits on the owner.

<a id="interface-OverviewCardView"></a>

**`OverviewCardView`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:449-492` · function · ×1 files · ×1 uses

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

One idea or plan: its title row (the title opens its document; a plan's is its tree's root row), an unstarted plan's approval line, its refusal, a link to its open questions in the Decide inbox (below a plan's root row), a plan's tree, an idea's agents.

<a id="interface-ParkToggle"></a>

**`ParkToggle`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:381-384` · function · ×1 files · ×1 uses

```tsx
export function ParkToggle({ card, actions }: { card: OverviewCard; actions: OverviewActions })
```

<a id="interface-ROW_CLASS"></a>

**`ROW_CLASS`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:76` · constant · ×1 files · ×4 uses

```tsx
export const ROW_CLASS
```

<a id="interface-RecordEntry"></a>

**`RecordEntry`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:67` · type · ×1 files · ×5 uses

```tsx
export type RecordEntry
```

A record a card, document or line edits.

<a id="interface-RecordRow"></a>

**`RecordRow`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:141-160` · function · ×1 files · ×10 uses

```tsx
export function RecordRow({ entry, actions, extraButtons, className, children }: {
  entry: RecordEntry
  actions: OverviewActions
  extraButtons?: ReactNode
  className?: string
  children: ReactNode
})
```

A record's row with its hover buttons (`extraButtons` first, then rename and delete).

<a id="interface-RecordTexts"></a>

**`RecordTexts`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:180-186` · function · ×1 files · ×4 uses

```tsx
export function RecordTexts({ entry, actions }: { entry: RecordEntry; actions: OverviewActions })
```

A record's text fields, edited in place; a specification's carry their labels (Today, Requirements, Constraints).

<a id="interface-RefusalNotice"></a>

**`RefusalNotice`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:406-413` · function · ×1 files · ×1 uses

```tsx
export function RefusalNotice({ refusal, onDismiss }: { refusal: string; onDismiss: () => void })
```

The core's message for a card's last failed action, with a Dismiss.

<a id="interface-SpecificationLineView"></a>

**`SpecificationLineView`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:310-323` · function · ×1 files · ×1 uses

```tsx
export function SpecificationLineView({ line, planId, actions }: { line: SpecificationLine; planId: string; actions: OverviewActions })
```

A specification line: dot, title (opening the plan `planId`'s document on its tab), stage and repository.

<a id="interface-SpecificationStage"></a>

**`SpecificationStage`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:298-307` · function · ×1 files · ×1 uses

```tsx
export function SpecificationStage({ line, actions }: { line: SpecificationLine; actions: OverviewActions })
```

A specification's stage: a button to the plan detail once the plan started, plain text before; nothing without a stage.

<a id="interface-TaskLineView"></a>

**`TaskLineView`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:333-341` · function · ×1 files · ×2 uses

```tsx
export function TaskLineView({ task }: { task: TaskLine })
```

A task: its agents' rows; its dot and title while it has none.

<a id="interface-answerQuestion"></a>

**`answerQuestion`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:226-231` · function · ×1 files · ×1 uses

```tsx
export function answerQuestion(line: QuestionLine, actions: Pick<OverviewActions, "brainstorm" | "run">, answer: string): Promise<boolean>
```

Records `answer` to the open question as one decision from the question and its ideas; false for a blank or refused answer.

<a id="interface-recordOf"></a>

**`recordOf`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:97-98` · constant · ×1 files · ×1 uses

```tsx
export const recordOf
```

<a id="interface-AgentRows"></a>

**`AgentRows`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:326-330` · function · ×0 files · ×0 uses

```tsx
export function AgentRows({ agents }: { agents: readonly AgentEntry[] })
```

One AgentLine per agent, each opening its window; nothing without a window host.
