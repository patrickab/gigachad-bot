# `src/frontend/features/pi/BrainstormCards.tsx`

The Brainstorm tab's flat cards (contract brainstorm-overview) and the record pieces its documents…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ElevatedContainer.tsx`](../../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/features/pi/AgentLine.tsx`](AgentLine.tsx.md)
- [`src/frontend/features/pi/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/pi/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/pi/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/pi/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OverviewActions`](#interface-OverviewActions) | interface | ×2 | ×11 | What a card reaches: the brainstorm and its edits, `run` (shows a failed edit on this card, answers success), plan… | `src/frontend/features/pi/BrainstormCards.tsx:48-54` |
| [`ApprovalControls`](#interface-ApprovalControls) | function | ×1 | ×1 | A not yet started plan's architect switch and approval button; the architect is read at the start, so approval fixes it. | `src/frontend/features/pi/BrainstormCards.tsx:332-347` |
| [`CardFacts`](#interface-CardFacts) | function | ×1 | ×1 | A card's numbers: an idea's decided and open counts, a plan's progress, open points and cost. | `src/frontend/features/pi/BrainstormCards.tsx:320-323` |
| [`DOT_LABEL`](#interface-DOT_LABEL) | constant | ×1 | ×2 |  | `src/frontend/features/pi/BrainstormCards.tsx:63-65` |
| [`DocumentLink`](#interface-DocumentLink) | function | ×1 | ×2 | A link to the document `target`. | `src/frontend/features/pi/BrainstormCards.tsx:196-198` |
| [`Dot`](#interface-Dot) | function | ×1 | ×4 |  | `src/frontend/features/pi/BrainstormCards.tsx:107-113` |
| [`FAINT_CLASS`](#interface-FAINT_CLASS) | constant | ×1 | ×5 |  | `src/frontend/features/pi/BrainstormCards.tsx:71` |
| [`FastLaneCardView`](#interface-FastLaneCardView) | function | ×1 | ×1 | A fast-lane task's card, like a plan card: its title with "fast lane", state and cost, its question while it waits,… | `src/frontend/features/pi/BrainstormCards.tsx:417-435` |
| [`LinesField`](#interface-LinesField) | function | ×1 | ×3 | A lines field (a specification's today, requirements, constraints) as a list; its Edit button edits it in place with a… | `src/frontend/features/pi/BrainstormCards.tsx:172-193` |
| [`OpenQuestion`](#interface-OpenQuestion) | function | ×1 | ×2 | An open question: its title, full text and answer field, always shown, since it waits on the owner. | `src/frontend/features/pi/BrainstormCards.tsx:241-255` |
| [`OverviewCardView`](#interface-OverviewCardView) | function | ×1 | ×1 | One idea or plan: its title row (the title opens its document; a plan's is its tree's root row), its refusal, open… | `src/frontend/features/pi/BrainstormCards.tsx:373-413` |
| [`ParkToggle`](#interface-ParkToggle) | function | ×1 | ×1 |  | `src/frontend/features/pi/BrainstormCards.tsx:325-329` |
| [`ROW_CLASS`](#interface-ROW_CLASS) | constant | ×1 | ×4 |  | `src/frontend/features/pi/BrainstormCards.tsx:67` |
| [`RecordEntry`](#interface-RecordEntry) | type | ×1 | ×5 | A record a card, document or line edits. | `src/frontend/features/pi/BrainstormCards.tsx:57` |
| [`RecordRow`](#interface-RecordRow) | function | ×1 | ×10 | A record's row with its hover buttons (`extraButtons` first, then rename and delete); renaming replaces the row,… | `src/frontend/features/pi/BrainstormCards.tsx:116-148` |
| [`RecordTexts`](#interface-RecordTexts) | function | ×1 | ×4 | A record's text fields, edited in place; a specification's carry their labels (Today, Requirements, Constraints). | `src/frontend/features/pi/BrainstormCards.tsx:163-169` |
| [`RefusalNotice`](#interface-RefusalNotice) | function | ×1 | ×1 | The core's message for a card's last failed action, with a Dismiss. | `src/frontend/features/pi/BrainstormCards.tsx:350-357` |
| [`SpecificationLineView`](#interface-SpecificationLineView) | function | ×1 | ×1 | A specification line: dot, title (opening the plan `planId`'s document on its tab), stage and repository. | `src/frontend/features/pi/BrainstormCards.tsx:270-283` |
| [`SpecificationStage`](#interface-SpecificationStage) | function | ×1 | ×1 | A specification's stage: a button to the plan detail once the plan started, plain text before; nothing without a stage. | `src/frontend/features/pi/BrainstormCards.tsx:258-267` |
| [`TaskLineView`](#interface-TaskLineView) | function | ×1 | ×2 | A task: its agents' rows; its dot and title while it has none. | `src/frontend/features/pi/BrainstormCards.tsx:293-301` |
| [`recordOf`](#interface-recordOf) | constant | ×1 | ×1 |  | `src/frontend/features/pi/BrainstormCards.tsx:81-82` |
| [`AgentRows`](#interface-AgentRows) | function | ×0 | ×0 | One AgentLine per agent, each opening its window; nothing without a window host. | `src/frontend/features/pi/BrainstormCards.tsx:286-290` |

<a id="interface-OverviewActions"></a>

**`OverviewActions`** · `src/frontend/features/pi/BrainstormCards.tsx:48-54` · interface · ×2 files · ×11 uses

```tsx
export interface OverviewActions
```

What a card reaches: the brainstorm and its edits, `run` (shows a failed edit on this card, answers success), plan details, documents.

<a id="interface-ApprovalControls"></a>

**`ApprovalControls`** · `src/frontend/features/pi/BrainstormCards.tsx:332-347` · function · ×1 files · ×1 uses

```tsx
export function ApprovalControls({ card, actions }: { card: PlanCard; actions: OverviewActions })
```

A not yet started plan's architect switch and approval button; the architect is read at the start, so approval fixes it.

<a id="interface-CardFacts"></a>

**`CardFacts`** · `src/frontend/features/pi/BrainstormCards.tsx:320-323` · function · ×1 files · ×1 uses

```tsx
export function CardFacts({ card }: { card: OverviewCard })
```

A card's numbers: an idea's decided and open counts, a plan's progress, open points and cost.

<a id="interface-DOT_LABEL"></a>

**`DOT_LABEL`** · `src/frontend/features/pi/BrainstormCards.tsx:63-65` · constant · ×1 files · ×2 uses

```tsx
export const DOT_LABEL: Record<OverviewDot, string>
```

<a id="interface-DocumentLink"></a>

**`DocumentLink`** · `src/frontend/features/pi/BrainstormCards.tsx:196-198` · function · ×1 files · ×2 uses

```tsx
export function DocumentLink({ target, title, actions }: { target: DocumentTarget; title: string; actions: OverviewActions })
```

A link to the document `target`.

<a id="interface-Dot"></a>

**`Dot`** · `src/frontend/features/pi/BrainstormCards.tsx:107-113` · function · ×1 files · ×4 uses

```tsx
export function Dot({ dot, className }: { dot: OverviewDot; className?: string })
```

<a id="interface-FAINT_CLASS"></a>

**`FAINT_CLASS`** · `src/frontend/features/pi/BrainstormCards.tsx:71` · constant · ×1 files · ×5 uses

```tsx
export const FAINT_CLASS
```

<a id="interface-FastLaneCardView"></a>

**`FastLaneCardView`** · `src/frontend/features/pi/BrainstormCards.tsx:417-435` · function · ×1 files · ×1 uses

```tsx
export function FastLaneCardView({ card }: { card: FastLaneCard })
```

A fast-lane task's card, like a plan card: its title with "fast lane", state and cost, its question while it waits,
then its task as a one-agent tree (the coder's row, same columns).

<a id="interface-LinesField"></a>

**`LinesField`** · `src/frontend/features/pi/BrainstormCards.tsx:172-193` · function · ×1 files · ×3 uses

```tsx
export function LinesField({ entry, field, label, actions }: { entry: RecordEntry; field: PropertyKey; label: string; actions: OverviewActions })
```

A lines field (a specification's today, requirements, constraints) as a list; its Edit button edits it in place with a reason.

<a id="interface-OpenQuestion"></a>

**`OpenQuestion`** · `src/frontend/features/pi/BrainstormCards.tsx:241-255` · function · ×1 files · ×2 uses

```tsx
export function OpenQuestion({ line, isWaitingOnOwner, actions }: { line: QuestionLine; isWaitingOnOwner: boolean; actions: OverviewActions })
```

An open question: its title, full text and answer field, always shown, since it waits on the owner.

<a id="interface-OverviewCardView"></a>

**`OverviewCardView`** · `src/frontend/features/pi/BrainstormCards.tsx:373-413` · function · ×1 files · ×1 uses

```tsx
export function OverviewCardView({ card, refusal, onDismissRefusal, actions }: {
  card: OverviewCard
  /** The core's message for the card's last failed action; null when none or dismissed. */
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
})
```

One idea or plan: its title row (the title opens its document; a plan's is its tree's root row), its refusal, open questions waiting on the owner (below a plan's root row), a plan's tree, an idea's agents.

<a id="interface-ParkToggle"></a>

**`ParkToggle`** · `src/frontend/features/pi/BrainstormCards.tsx:325-329` · function · ×1 files · ×1 uses

```tsx
export function ParkToggle({ idea, actions }: { idea: BrainstormIdea; actions: OverviewActions })
```

<a id="interface-ROW_CLASS"></a>

**`ROW_CLASS`** · `src/frontend/features/pi/BrainstormCards.tsx:67` · constant · ×1 files · ×4 uses

```tsx
export const ROW_CLASS
```

<a id="interface-RecordEntry"></a>

**`RecordEntry`** · `src/frontend/features/pi/BrainstormCards.tsx:57` · type · ×1 files · ×5 uses

```tsx
export type RecordEntry
```

A record a card, document or line edits.

<a id="interface-RecordRow"></a>

**`RecordRow`** · `src/frontend/features/pi/BrainstormCards.tsx:116-148` · function · ×1 files · ×10 uses

```tsx
export function RecordRow({ entry, actions, extraButtons, className, children }: {
  entry: RecordEntry
  actions: OverviewActions
  extraButtons?: ReactNode
  className?: string
  children: ReactNode
})
```

A record's row with its hover buttons (`extraButtons` first, then rename and delete); renaming replaces the row, deleting asks below it.

<a id="interface-RecordTexts"></a>

**`RecordTexts`** · `src/frontend/features/pi/BrainstormCards.tsx:163-169` · function · ×1 files · ×4 uses

```tsx
export function RecordTexts({ entry, actions }: { entry: RecordEntry; actions: OverviewActions })
```

A record's text fields, edited in place; a specification's carry their labels (Today, Requirements, Constraints).

<a id="interface-RefusalNotice"></a>

**`RefusalNotice`** · `src/frontend/features/pi/BrainstormCards.tsx:350-357` · function · ×1 files · ×1 uses

```tsx
export function RefusalNotice({ refusal, onDismiss }: { refusal: string; onDismiss: () => void })
```

The core's message for a card's last failed action, with a Dismiss.

<a id="interface-SpecificationLineView"></a>

**`SpecificationLineView`** · `src/frontend/features/pi/BrainstormCards.tsx:270-283` · function · ×1 files · ×1 uses

```tsx
export function SpecificationLineView({ line, planId, actions }: { line: SpecificationLine; planId: string; actions: OverviewActions })
```

A specification line: dot, title (opening the plan `planId`'s document on its tab), stage and repository.

<a id="interface-SpecificationStage"></a>

**`SpecificationStage`** · `src/frontend/features/pi/BrainstormCards.tsx:258-267` · function · ×1 files · ×1 uses

```tsx
export function SpecificationStage({ line, actions }: { line: SpecificationLine; actions: OverviewActions })
```

A specification's stage: a button to the plan detail once the plan started, plain text before; nothing without a stage.

<a id="interface-TaskLineView"></a>

**`TaskLineView`** · `src/frontend/features/pi/BrainstormCards.tsx:293-301` · function · ×1 files · ×2 uses

```tsx
export function TaskLineView({ task }: { task: TaskLine })
```

A task: its agents' rows; its dot and title while it has none.

<a id="interface-recordOf"></a>

**`recordOf`** · `src/frontend/features/pi/BrainstormCards.tsx:81-82` · constant · ×1 files · ×1 uses

```tsx
export const recordOf
```

<a id="interface-AgentRows"></a>

**`AgentRows`** · `src/frontend/features/pi/BrainstormCards.tsx:286-290` · function · ×0 files · ×0 uses

```tsx
export function AgentRows({ agents }: { agents: readonly AgentEntry[] })
```

One AgentLine per agent, each opening its window; nothing without a window host.
