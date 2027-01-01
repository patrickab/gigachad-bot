# `src/frontend/features/factory/panel/BrainstormDocument.tsx`

Full page for one brainstorm idea or plan, with its texts, questions, specifications and work

Cards in the overview stay short; this page holds the depth: texts edited in place, questions with their answers, decisions, points, feedback and the work done. A plan's specifications stand as fold-out rows, one open at a time, and an outline jumps to the sections below them.

Consumes:
- The document model, which decides the sections, their order and headings, which specification is unfolded and whether its texts are there
- The record pieces of the brainstorm cards for every editable part
- The unfolded specification (`tab`), held by the caller
- The caller's actions with the loaded brainstorm in them, through which an ended plan is loaded

Provides:
- The document view with its header, specifications, outline and sections
- Edits and refusals reported against the document's card through the caller's actions
- Showing an ended plan that is not loaded loads it
- Where the caller passes a chat, selected text of the page or of an unfolded specification can be asked about or commented on, naming the record to the chat's agent

Invariants:
- A section shows only when the model lists a heading for it; content prepared for an unlisted section is never drawn
- Points and feedback are read only

Facts:
- A folded specification's content is unmounted, so an editor open in it ends when it folds
- A specification another plan builds on shows its texts here only when no card has its plan's name and its texts are loaded
- The outline shows only with more than one heading and lists no specification's sections
- The document prop shadows the browser's global document, so DOM access needs globalThis.document
- A new section needs both a heading in the model and a content entry here

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/content/passages/passageText.ts`](../../../components/content/passages/passageText.ts.md)
- [`src/frontend/components/content/passages/shownText.ts`](../../../components/content/passages/shownText.ts.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](FactoryTree.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planChangelog.ts`](planChangelog.ts.md)
- [`src/frontend/features/factory/panel/planGoals.ts`](planGoals.ts.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](planGraph/StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../../pi/factory/ThreadItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanDiscussion`](#interface-PlanDiscussion) | interface | ×2 | ×3 | The chat a document is discussed with. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:34-38` |
| [`BrainstormDocument`](#interface-BrainstormDocument) | function | ×1 | ×1 | `goals` are those of a plan. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:278-314` |
| [`GoalDocument`](#interface-GoalDocument) | function | ×1 | ×1 | A goal of the plan `card`: what must hold, then the tasks that build it. `unloadedPart` stands for tasks not loaded yet. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:317-350` |
| [`More`](#interface-More) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/BrainstormDocument.tsx:259-261` |

<a id="interface-PlanDiscussion"></a>

**`PlanDiscussion`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:34-38` · interface · ×2 files · ×3 uses

```tsx
export interface PlanDiscussion
```

The chat a document is discussed with.

<a id="interface-BrainstormDocument"></a>

**`BrainstormDocument`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:278-314` · function · ×1 files · ×1 uses

```tsx
export function BrainstormDocument({ document, repo, goals, actions, treeWork, state, more, discussion, isShown }: DocumentProps & {
  document: BrainstormDocumentModel
  repo: string
  goals: readonly Goal[]
})
```

`goals` are those of a plan.

<a id="interface-GoalDocument"></a>

**`GoalDocument`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:317-350` · function · ×1 files · ×1 uses

```tsx
export function GoalDocument({ card, goal, tasks, unloadedPart, actions, treeWork, state, more, discussion, isShown }: DocumentProps & {
  card: PlanCard
  goal: Goal
  tasks: readonly WorkNode[]
  unloadedPart: ReactNode
})
```

A goal of the plan `card`: what must hold, then the tasks that build it. `unloadedPart` stands for tasks not loaded yet.

<a id="interface-More"></a>

**`More`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:259-261` · function · ×1 files · ×2 uses

```tsx
export function More({ isOpenAtFirst = false, children }: { isOpenAtFirst?: boolean; children: ReactNode })
```
