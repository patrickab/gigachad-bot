# `src/frontend/features/factory/panel/BrainstormDocument.tsx`

Full pages for a brainstorm idea, a plan and a plan's goal, with texts edited in place and the work on them.

Cards in the overview stay short; these pages hold the depth: state, texts, questions, decisions and goals, with what is seldom needed behind one "More". A landed plan shows what the repository's changelog says it changed, its goals folded below.

Consumes:
- The document model, which decides the sections, their order and headings, and which of them go behind "More"
- The record pieces of the brainstorm cards for every editable part
- The caller's actions, the work tree's nodes and facts, and its parts for state, extra details and an unloaded plan
- The repository's changelog from the factory, for a landed plan

Provides:
- The idea or plan page and the goal page
- The goals of a plan not yet started fold out to all they ask for
- Links to ideas and plans draw the state of their work, not only the card's own
- Where the caller passes a chat, selected text of the page or of a folded-out goal can be asked about or commented on, naming the record to the chat's agent

Invariants:
- A section shows only when the model lists a heading for it; content prepared for an unlisted section is never drawn
- Points and feedback are read only

Facts:
- A folded goal's content is unmounted, so an editor open in it ends when it folds
- A specification another plan builds on shows its texts here only when no card has its plan's name
- A changelog that cannot be read shows the failure with a retry above the goals; one without an entry for the plan shows the goals alone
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
