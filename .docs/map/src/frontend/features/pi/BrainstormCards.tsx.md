# `src/frontend/features/pi/BrainstormCards.tsx`

Cards for brainstorm ideas, plans and fast-lane tasks, plus the editable record pieces that documents and inbox reuse.

A brainstorm is the shared record of ideas, questions, decisions and plans the agent factory works from. The factory panel lists these cards; a card stays short and links on to the idea's or plan's full document and to the inbox of open questions. The same pieces for renaming, deleting, editing texts, answering, parking and approving are reused by the document page, so edits behave alike in both places; the plan graph approves plans through controls of its own.

Consumes:
- Cards already derived from the brainstorm answer by the overview model; stages, dots, counts and a plan's offered park action are not computed from raw logs here
- The brainstorm's edit, add and purge actions, passed in through the caller's actions object
- The list of editable fields per record kind, which decides what a record's title and text fields are
- An agent window host from context; without one, the agent rows of ideas and tasks are not drawn, and those in a plan's or fast-lane card's tree are drawn but open nothing
- The factory core moving a plan's specifications with its new name: a rename here sends the one plan edit

Provides:
- Record editing in place, with a reason, for the brainstorm record kinds a card may edit; points and feedback are not among them
- The answer field and the one way an answer to an open question is recorded, used by documents and the Decide inbox
- Park and Unpark of an idea, and of a plan where its work node offers it
- Approval and architect controls of a plan that has not started and is not parked

Invariants:
- Every edit, add and purge goes through the caller's run function, so a refusal shows where the caller bound it: on the card, or on the row in the Decide inbox
- An answer is recorded as exactly one decision whose sources are the question and its ideas: first non-blank line is the title, the rest the text
- The architect switch is disabled once a plan is approved, because the architect is read at the plan's start
- Approval controls show only while the plan has not started and is not parked

State:
- Renaming, editing and answer drafts live in component state; an answer draft clears after a successful send or Escape and is lost when its field unmounts, for example when its inbox row is collapsed

Facts:
- The answer field deliberately does not use the inline text editor: that one saves on blur and would record a decision when focus merely leaves
- Delete acts at once, without a confirmation
- Older records can lack a text field; editors treat it as empty
- A fast-lane card links to no inbox row because a coder's question there goes to the supervisor, not the owner

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ElevatedContainer.tsx`](../../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/features/pi/AgentLine.tsx`](AgentLine.tsx.md)
- [`src/frontend/features/pi/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/pi/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/pi/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/pi/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/pi/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/pi/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OverviewActions`](#interface-OverviewActions) | interface | ×2 | ×11 | What a card reaches: the brainstorm and its edits, `run` (shows a failed edit on this card, answers success), plan… | `src/frontend/features/pi/BrainstormCards.tsx:51-59` |
| [`AnswerField`](#interface-AnswerField) | function | ×1 | ×1 | An answer field: Enter sends the draft, Esc clears it, leaving keeps it; the draft clears once `onSend` answers true.… | `src/frontend/features/pi/BrainstormCards.tsx:205-246` |
| [`ApprovalControls`](#interface-ApprovalControls) | function | ×1 | ×1 | A not yet started plan's architect switch and approval button; the architect is read at the start, so approval fixes it. | `src/frontend/features/pi/BrainstormCards.tsx:344-360` |
| [`CardFacts`](#interface-CardFacts) | function | ×1 | ×1 | A card's numbers: an idea's decided and open counts, a plan's progress, open points and cost. | `src/frontend/features/pi/BrainstormCards.tsx:328-331` |
| [`DOT_LABEL`](#interface-DOT_LABEL) | constant | ×1 | ×2 |  | `src/frontend/features/pi/BrainstormCards.tsx:67-69` |
| [`DocumentLink`](#interface-DocumentLink) | function | ×1 | ×2 | A link to the document `target`. | `src/frontend/features/pi/BrainstormCards.tsx:181-183` |
| [`Dot`](#interface-Dot) | function | ×1 | ×4 |  | `src/frontend/features/pi/BrainstormCards.tsx:97-103` |
| [`FAINT_CLASS`](#interface-FAINT_CLASS) | constant | ×1 | ×5 |  | `src/frontend/features/pi/BrainstormCards.tsx:75` |
| [`FastLaneCardView`](#interface-FastLaneCardView) | function | ×1 | ×1 | A fast-lane task's card, like a plan card: its title with "fast lane", state and cost, then its task as a one-agent… | `src/frontend/features/pi/BrainstormCards.tsx:453-470` |
| [`LinesField`](#interface-LinesField) | function | ×1 | ×3 | A lines field (a specification's today, requirements, constraints) as a list; its Edit button edits it in place with a… | `src/frontend/features/pi/BrainstormCards.tsx:157-178` |
| [`OpenQuestion`](#interface-OpenQuestion) | function | ×1 | ×2 | An open question: its title, full text and answer field, always shown, since it waits on the owner. | `src/frontend/features/pi/BrainstormCards.tsx:249-263` |
| [`OverviewCardView`](#interface-OverviewCardView) | function | ×1 | ×1 | One idea or plan: its title row (the title opens its document; a plan's is its tree's root row), an unstarted plan's… | `src/frontend/features/pi/BrainstormCards.tsx:406-449` |
| [`ParkToggle`](#interface-ParkToggle) | function | ×1 | ×1 | Park or Unpark: an idea has one of them always, a plan where the factory offers it. | `src/frontend/features/pi/BrainstormCards.tsx:334-341` |
| [`ROW_CLASS`](#interface-ROW_CLASS) | constant | ×1 | ×4 |  | `src/frontend/features/pi/BrainstormCards.tsx:71` |
| [`RecordEntry`](#interface-RecordEntry) | type | ×1 | ×5 | A record a card, document or line edits. | `src/frontend/features/pi/BrainstormCards.tsx:62` |
| [`RecordRow`](#interface-RecordRow) | function | ×1 | ×10 | A record's row with its hover buttons (`extraButtons` first, then rename and delete); renaming replaces the row, delete… | `src/frontend/features/pi/BrainstormCards.tsx:106-131` |
| [`RecordTexts`](#interface-RecordTexts) | function | ×1 | ×4 | A record's text fields, edited in place; a specification's carry their labels (Today, Requirements, Constraints). | `src/frontend/features/pi/BrainstormCards.tsx:148-154` |
| [`RefusalNotice`](#interface-RefusalNotice) | function | ×1 | ×1 | The core's message for a card's last failed action, with a Dismiss. | `src/frontend/features/pi/BrainstormCards.tsx:363-370` |
| [`SpecificationLineView`](#interface-SpecificationLineView) | function | ×1 | ×1 | A specification line: dot, title (opening the plan `planId`'s document on its tab), stage and repository. | `src/frontend/features/pi/BrainstormCards.tsx:278-291` |
| [`SpecificationStage`](#interface-SpecificationStage) | function | ×1 | ×1 | A specification's stage: a button to the plan detail once the plan started, plain text before; nothing without a stage. | `src/frontend/features/pi/BrainstormCards.tsx:266-275` |
| [`TaskLineView`](#interface-TaskLineView) | function | ×1 | ×2 | A task: its agents' rows; its dot and title while it has none. | `src/frontend/features/pi/BrainstormCards.tsx:301-309` |
| [`answerQuestion`](#interface-answerQuestion) | function | ×1 | ×1 | Records `answer` to the open question as one decision from the question and its ideas; false for a blank or refused… | `src/frontend/features/pi/BrainstormCards.tsx:194-199` |
| [`recordOf`](#interface-recordOf) | constant | ×1 | ×1 |  | `src/frontend/features/pi/BrainstormCards.tsx:85-86` |
| [`AgentRows`](#interface-AgentRows) | function | ×0 | ×0 | One AgentLine per agent, each opening its window; nothing without a window host. | `src/frontend/features/pi/BrainstormCards.tsx:294-298` |

<a id="interface-OverviewActions"></a>

**`OverviewActions`** · `src/frontend/features/pi/BrainstormCards.tsx:51-59` · interface · ×2 files · ×11 uses

```tsx
export interface OverviewActions
```

What a card reaches: the brainstorm and its edits, `run` (shows a failed edit on this card, answers success), plan details, documents.

<a id="interface-AnswerField"></a>

**`AnswerField`** · `src/frontend/features/pi/BrainstormCards.tsx:205-246` · function · ×1 files · ×1 uses

```tsx
export function AnswerField({ onSend, choices = [] }: { onSend: (answer: string) => Promise<boolean>; choices?: readonly string[] })
```

An answer field: Enter sends the draft, Esc clears it, leaving keeps it; the draft clears once `onSend` answers true.
`choices`: option letters drawn as one-click buttons sending `(<letter>)`, followed by the draft when there is one.

<a id="interface-ApprovalControls"></a>

**`ApprovalControls`** · `src/frontend/features/pi/BrainstormCards.tsx:344-360` · function · ×1 files · ×1 uses

```tsx
export function ApprovalControls({ card, actions }: { card: PlanCard; actions: OverviewActions })
```

A not yet started plan's architect switch and approval button; the architect is read at the start, so approval fixes it.

<a id="interface-CardFacts"></a>

**`CardFacts`** · `src/frontend/features/pi/BrainstormCards.tsx:328-331` · function · ×1 files · ×1 uses

```tsx
export function CardFacts({ card }: { card: OverviewCard })
```

A card's numbers: an idea's decided and open counts, a plan's progress, open points and cost.

<a id="interface-DOT_LABEL"></a>

**`DOT_LABEL`** · `src/frontend/features/pi/BrainstormCards.tsx:67-69` · constant · ×1 files · ×2 uses

```tsx
export const DOT_LABEL: Record<OverviewDot, string>
```

<a id="interface-DocumentLink"></a>

**`DocumentLink`** · `src/frontend/features/pi/BrainstormCards.tsx:181-183` · function · ×1 files · ×2 uses

```tsx
export function DocumentLink({ target, title, actions }: { target: DocumentTarget; title: string; actions: OverviewActions })
```

A link to the document `target`.

<a id="interface-Dot"></a>

**`Dot`** · `src/frontend/features/pi/BrainstormCards.tsx:97-103` · function · ×1 files · ×4 uses

```tsx
export function Dot({ dot, className }: { dot: OverviewDot; className?: string })
```

<a id="interface-FAINT_CLASS"></a>

**`FAINT_CLASS`** · `src/frontend/features/pi/BrainstormCards.tsx:75` · constant · ×1 files · ×5 uses

```tsx
export const FAINT_CLASS
```

<a id="interface-FastLaneCardView"></a>

**`FastLaneCardView`** · `src/frontend/features/pi/BrainstormCards.tsx:453-470` · function · ×1 files · ×1 uses

```tsx
export function FastLaneCardView({ card }: { card: FastLaneCard })
```

A fast-lane task's card, like a plan card: its title with "fast lane", state and cost, then its task as a one-agent tree (the
coder's row, same columns). A coder's question is the supervisor's, so the card links to no Decide row.

<a id="interface-LinesField"></a>

**`LinesField`** · `src/frontend/features/pi/BrainstormCards.tsx:157-178` · function · ×1 files · ×3 uses

```tsx
export function LinesField({ entry, field, label, actions }: { entry: RecordEntry; field: PropertyKey; label: string; actions: OverviewActions })
```

A lines field (a specification's today, requirements, constraints) as a list; its Edit button edits it in place with a reason.

<a id="interface-OpenQuestion"></a>

**`OpenQuestion`** · `src/frontend/features/pi/BrainstormCards.tsx:249-263` · function · ×1 files · ×2 uses

```tsx
export function OpenQuestion({ line, isWaitingOnOwner, actions }: { line: QuestionLine; isWaitingOnOwner: boolean; actions: OverviewActions })
```

An open question: its title, full text and answer field, always shown, since it waits on the owner.

<a id="interface-OverviewCardView"></a>

**`OverviewCardView`** · `src/frontend/features/pi/BrainstormCards.tsx:406-449` · function · ×1 files · ×1 uses

```tsx
export function OverviewCardView({ card, refusal, onDismissRefusal, actions }: {
  card: OverviewCard
  /** The core's message for the card's last failed action; null when none or dismissed. */
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
})
```

One idea or plan: its title row (the title opens its document; a plan's is its tree's root row), an unstarted plan's approval line, its refusal, a link to its open questions in the Decide inbox (below a plan's root row), a plan's tree, an idea's agents.

<a id="interface-ParkToggle"></a>

**`ParkToggle`** · `src/frontend/features/pi/BrainstormCards.tsx:334-341` · function · ×1 files · ×1 uses

```tsx
export function ParkToggle({ card, actions }: { card: OverviewCard; actions: OverviewActions })
```

Park or Unpark: an idea has one of them always, a plan where the factory offers it.

<a id="interface-ROW_CLASS"></a>

**`ROW_CLASS`** · `src/frontend/features/pi/BrainstormCards.tsx:71` · constant · ×1 files · ×4 uses

```tsx
export const ROW_CLASS
```

<a id="interface-RecordEntry"></a>

**`RecordEntry`** · `src/frontend/features/pi/BrainstormCards.tsx:62` · type · ×1 files · ×5 uses

```tsx
export type RecordEntry
```

A record a card, document or line edits.

<a id="interface-RecordRow"></a>

**`RecordRow`** · `src/frontend/features/pi/BrainstormCards.tsx:106-131` · function · ×1 files · ×10 uses

```tsx
export function RecordRow({ entry, actions, extraButtons, className, children }: {
  entry: RecordEntry
  actions: OverviewActions
  extraButtons?: ReactNode
  className?: string
  children: ReactNode
})
```

A record's row with its hover buttons (`extraButtons` first, then rename and delete); renaming replaces the row, delete acts at once.

<a id="interface-RecordTexts"></a>

**`RecordTexts`** · `src/frontend/features/pi/BrainstormCards.tsx:148-154` · function · ×1 files · ×4 uses

```tsx
export function RecordTexts({ entry, actions }: { entry: RecordEntry; actions: OverviewActions })
```

A record's text fields, edited in place; a specification's carry their labels (Today, Requirements, Constraints).

<a id="interface-RefusalNotice"></a>

**`RefusalNotice`** · `src/frontend/features/pi/BrainstormCards.tsx:363-370` · function · ×1 files · ×1 uses

```tsx
export function RefusalNotice({ refusal, onDismiss }: { refusal: string; onDismiss: () => void })
```

The core's message for a card's last failed action, with a Dismiss.

<a id="interface-SpecificationLineView"></a>

**`SpecificationLineView`** · `src/frontend/features/pi/BrainstormCards.tsx:278-291` · function · ×1 files · ×1 uses

```tsx
export function SpecificationLineView({ line, planId, actions }: { line: SpecificationLine; planId: string; actions: OverviewActions })
```

A specification line: dot, title (opening the plan `planId`'s document on its tab), stage and repository.

<a id="interface-SpecificationStage"></a>

**`SpecificationStage`** · `src/frontend/features/pi/BrainstormCards.tsx:266-275` · function · ×1 files · ×1 uses

```tsx
export function SpecificationStage({ line, actions }: { line: SpecificationLine; actions: OverviewActions })
```

A specification's stage: a button to the plan detail once the plan started, plain text before; nothing without a stage.

<a id="interface-TaskLineView"></a>

**`TaskLineView`** · `src/frontend/features/pi/BrainstormCards.tsx:301-309` · function · ×1 files · ×2 uses

```tsx
export function TaskLineView({ task }: { task: TaskLine })
```

A task: its agents' rows; its dot and title while it has none.

<a id="interface-answerQuestion"></a>

**`answerQuestion`** · `src/frontend/features/pi/BrainstormCards.tsx:194-199` · function · ×1 files · ×1 uses

```tsx
export function answerQuestion(line: QuestionLine, actions: Pick<OverviewActions, "brainstorm" | "run">, answer: string): Promise<boolean>
```

Records `answer` to the open question as one decision from the question and its ideas; false for a blank or refused answer.

<a id="interface-recordOf"></a>

**`recordOf`** · `src/frontend/features/pi/BrainstormCards.tsx:85-86` · constant · ×1 files · ×1 uses

```tsx
export const recordOf
```

<a id="interface-AgentRows"></a>

**`AgentRows`** · `src/frontend/features/pi/BrainstormCards.tsx:294-298` · function · ×0 files · ×0 uses

```tsx
export function AgentRows({ agents }: { agents: readonly AgentEntry[] })
```

One AgentLine per agent, each opening its window; nothing without a window host.
