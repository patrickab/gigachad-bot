# `src/frontend/features/factory/panel`

The agent factory's views in the app: plans and their progress, decisions awaiting the user, and analytics.

The agent factory has coding agents work in the background; these views are where its owner follows that work, answers and corrects the agents, and sees where money and time went. A wave is a batch of tasks built and merged together, and a brainstorm is the factory's record of plans, ideas, questions and decisions. The app shell, the other factory screens and the coding-agent tab show these views.

Hooks such as useBrainstorm.ts, useSessionWaves.ts and useFastLaneTasks.ts read the factory's answers through reads shared between views; the factory overview reads only while it is shown. Plain TypeScript models (brainstormOverview.ts, then brainstormDocument.ts and decideInbox.ts) turn the brainstorm into cards, documents and the inbox of open decisions, which the components draw. The owner's changes to the brainstorm go back under the session the view belongs to, without which the factory refuses them, and the factory refuses an edit of a field that changed meanwhile. A failed read of the brainstorm keeps the last answer and reports why.

## Boundaries

- The coding-agent feature (`features/pi`) may import this directory but not the rest of `features/factory` (src/frontend/eslint.config.mjs)

## Where to change

- Which section, card or status a plan, idea or task gets: `src/frontend/features/factory/panel/brainstormOverview.ts`, `src/frontend/features/factory/panel/fastLaneCards.ts`, `src/frontend/features/factory/panel/planTree.ts`
- Add a section to a plan or idea page (needs a heading and its content): `src/frontend/features/factory/panel/BrainstormDocument.tsx`, `src/frontend/features/factory/panel/brainstormDocument.ts`
- How the user answers, edits or deletes a brainstorm item: `src/frontend/features/factory/panel/BrainstormCards.tsx`, `src/frontend/features/factory/panel/useBrainstorm.ts`
- Show more of a session's waves (a new part of the factory's answer must also be asked for in `lib/client/state/factoryViews.ts`): `src/frontend/features/factory/panel/useSessionWaves.ts`
- Add or rearrange a section of the analytics page: `src/frontend/features/factory/panel/InsightCharts.tsx`, `src/frontend/features/factory/panel/WaveAnalytics.tsx`

## Parent

- [`src/frontend/features/factory/`](../factory.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`planGraph/`](panel/planGraph.md)                                | The factory panel's graph of plans, waves and tasks, showing what waits for what, with details for each card. |
| [`setup/`](panel/setup.md)                                        | The form in which the user sets up a repository's `factory.yaml`, the settings file of the agent factory. |
| [`AgentLine.tsx`](panel/AgentLine.tsx.md)                         | One-line row for a factory agent (role, name, tier, tokens, cost) that opens the agent on click |
| [`BrainstormCards.tsx`](panel/BrainstormCards.tsx.md)             | Draws the Plans view's idea and plan cards and the editable record pieces that brainstorm documents reuse. |
| [`BrainstormDocument.tsx`](panel/BrainstormDocument.tsx.md)       | Full page for one brainstorm idea or plan, with its texts, questions, specifications and work |
| [`DecideInbox.tsx`](panel/DecideInbox.tsx.md)                     | Inbox in the factory panel of what waits on the owner; a row expands to its answer control or a link to the plan |
| [`DecidedForYou.tsx`](panel/DecidedForYou.tsx.md)                 | List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction |
| [`FactoryDocs.tsx`](panel/FactoryDocs.tsx.md)                     | Page showing how much of the repository's map an orchestrator or coder agent loads, with token counts and texts |
| [`FactoryGraphPage.tsx`](panel/FactoryGraphPage.tsx.md)           | Page with the graph of all of a repository's plans and the links between them. |
| [`FactoryItemPage.tsx`](panel/FactoryItemPage.tsx.md)             | Page of one plan, idea, wave or task of the factory: its document and state, or its plan's tree or graph |
| [`FactoryRelease.tsx`](panel/FactoryRelease.tsx.md)               | Shows that the running factory is behind its master branch, with a button to promote it |
| [`FactorySidebar.tsx`](panel/FactorySidebar.tsx.md)               | The factory overview in a sidebar: ideas, plans and fast-lane tasks, what to decide and what was decided |
| [`InsightBlockers.tsx`](panel/InsightBlockers.tsx.md)             | Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log |
| [`InsightCharts.tsx`](panel/InsightCharts.tsx.md)                 | Charts and small shared parts of the factory's analytics page: bars, box plots, stacked bars and a trend |
| [`InsightContext.tsx`](panel/InsightContext.tsx.md)               | Analytics views of what fills each agent role's context and what orchestrating the work costs |
| [`InsightHandOvers.tsx`](panel/InsightHandOvers.tsx.md)           | Table on the factory's analytics page of how agents' result hand-overs went, per role |
| [`InsightRuntime.tsx`](panel/InsightRuntime.tsx.md)               | Analytics views of where the factory's running time went and how many agents worked in parallel |
| [`InsightSpecifications.tsx`](panel/InsightSpecifications.tsx.md) | Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took |
| [`InsightStandstills.tsx`](panel/InsightStandstills.tsx.md)       | Analytics section on how long waves stood still while nobody was asked, by week, plan and cause |
| [`InsightSummary.tsx`](panel/InsightSummary.tsx.md)               | The top of the factory's analytics page: what got better or worse in the recent waves |
| [`InsightSwimlanes.tsx`](panel/InsightSwimlanes.tsx.md)           | Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role |
| [`PlanTree.tsx`](panel/PlanTree.tsx.md)                           | Draws the tree of a plan card: its header, branches, tasks and agents with figures or a timeline |
| [`UnloadedPlan.tsx`](panel/UnloadedPlan.tsx.md)                   | Loads an ended plan once a view opens it, and shows the loading state or the failure in its place |
| [`WaveAnalytics.tsx`](panel/WaveAnalytics.tsx.md)                 | The factory's analytics page: where money and time went, for all waves or a single one |
| [`agentWindow.ts`](panel/agentWindow.ts.md)                       | The context through which any view below the app shell opens a factory agent's page |
| [`brainstormDocument.ts`](panel/brainstormDocument.ts.md)         | Builds the readable page of one brainstorm idea or plan: its tabs, headings and merged question and decision lists |
| [`brainstormOverview.ts`](panel/brainstormOverview.ts.md)         | The model of the factory overview: every idea and plan of a brainstorm as a card in one section |
| [`cardRuns.ts`](panel/cardRuns.ts.md)                             | Runs the owner's actions on a factory card and keeps a failure's message with that card |
| [`decideInbox.ts`](panel/decideInbox.ts.md)                       | Collects the open brainstorm questions and unapproved plans that wait on the owner into one ordered list |
| [`decisionsByNodeId.ts`](panel/decisionsByNodeId.ts.md)           | Hook giving the owner's open decisions by plan graph node without changing identity needlessly |
| [`fastLaneCards.ts`](panel/fastLaneCards.ts.md)                   | Turns factory tasks started outside a plan into cards of the Plans tab's Building and Landed sections |
| [`mapAgentView.ts`](panel/mapAgentView.ts.md)                     | Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts |
| [`planTree.ts`](panel/planTree.ts.md)                             | Builds the tree of a plan card from the brainstorm graph, and derives the statuses of plans and their work |
| [`sortableTable.tsx`](panel/sortableTable.tsx.md)                 | Shared cell styles, sortable column headers and row sorting for the factory's analytics tables |
| [`useBrainstorm.ts`](panel/useBrainstorm.ts.md)                   | Loads a repository's brainstorm, keeps it current and sends the owner's additions, edits and deletions. |
| [`useFastLaneTasks.ts`](panel/useFastLaneTasks.ts.md)             | Gives the Plans tab a repository's fast-lane factory tasks and the time they were read. |
| [`usePlanPages.ts`](panel/usePlanPages.ts.md)                     | Reads a repository's brainstorm for the factory's plan pages: cards, plan graph inputs and open decisions |
| [`useSessionWaves.ts`](panel/useSessionWaves.ts.md)               | Loads the factory work of one agent session: its waves as rows, active agents, cost and brainstorm |
| [`waveAnalytics.ts`](panel/waveAnalytics.ts.md)                   | Defines the columns, cell texts and sort values of the table of what each agent of a factory wave used and cost |
| [`waveTone.ts`](panel/waveTone.ts.md)                             | The tone of a wave's dot, and whether the wave has ended. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/passages/`](../../components/content/passages.md)
- [`src/frontend/components/diagram/`](../../components/diagram.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../../lib/factory-answers.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/factory/`](../factory.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/factory/`](../pi/factory.md)
- [`src/frontend/features/pi/repo-map/`](../pi/repo-map.md)
- [`src/frontend/features/pi/session-page/`](../pi/session-page.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isWaveFinal`](panel/waveTone.ts.md#interface-isWaveFinal) | constant | ×6 | ×8 |  | `src/frontend/features/factory/panel/waveTone.ts:5` |
| [`DocumentTarget`](panel/brainstormDocument.ts.md#interface-DocumentTarget) | interface | ×4 | ×5 | `documentId` is the id of a card, or of a wave or task, which has no document. | `src/frontend/features/factory/panel/brainstormDocument.ts:9-14` |
| [`OVERVIEW_TAB`](panel/brainstormDocument.ts.md#interface-OVERVIEW_TAB) | constant | ×4 | ×7 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:5` |
| [`waveTone`](panel/waveTone.ts.md#interface-waveTone) | function | ×4 | ×3 |  | `src/frontend/features/factory/panel/waveTone.ts:7-12` |
| [`DocumentTab`](panel/brainstormDocument.ts.md#interface-DocumentTab) | type | ×3 | ×4 | OVERVIEW_TAB or a specification's record id. | `src/frontend/features/factory/panel/brainstormDocument.ts:7` |
| [`DocumentView`](panel/brainstormDocument.ts.md#interface-DocumentView) | type | ×3 | ×4 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:15` |
| [`FactorySetupDialog`](panel/setup/FactorySetupDialog.tsx.md#interface-FactorySetupDialog) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` |
| [`PlanCard`](panel/brainstormOverview.ts.md#interface-PlanCard) | interface | ×3 | ×6 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:78-102` |
| [`useAgentWindow`](panel/agentWindow.ts.md#interface-useAgentWindow) | function | ×3 | ×3 | Null where there is no place to open an agent's page, as on the phone. | `src/frontend/features/factory/panel/agentWindow.ts:15-17` |
| [`AGENT_VIEW`](panel/agentWindow.ts.md#interface-AGENT_VIEW) | constant | ×2 | ×3 | The kind under which an agent's page is known to the snap views. | `src/frontend/features/factory/panel/agentWindow.ts:7` |
| [`AgentWindowContext`](panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/agentWindow.ts:12` |
| [`ConventionalTitle`](panel/PlanTree.tsx.md#interface-ConventionalTitle) | function | ×2 | ×2 | A conventional commit title with its scope, else its type, as a tag. | `src/frontend/features/factory/panel/PlanTree.tsx:343-351` |
| [`FactoryGraphPage`](panel/FactoryGraphPage.tsx.md#interface-FactoryGraphPage) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/FactoryGraphPage.tsx:18-51` |
| [`AgentLine`](panel/AgentLine.tsx.md#interface-AgentLine) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/AgentLine.tsx:25-38` |
| [`BrainstormData`](panel/useBrainstorm.ts.md#interface-BrainstormData) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/useBrainstorm.ts:14-32` |
| [`FactoryDocs`](panel/FactoryDocs.tsx.md#interface-FactoryDocs) | function | ×1 | ×1 | `onOpenPart` gets the role whose view holds the part. | `src/frontend/features/factory/panel/FactoryDocs.tsx:121-135` |
| [`FactoryItemPage`](panel/FactoryItemPage.tsx.md#interface-FactoryItemPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryItemPage.tsx:44-146` |
| [`FactorySetupForm`](panel/setup/FactorySetupForm.tsx.md#interface-FactorySetupForm) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` |
| [`FactorySidebar`](panel/FactorySidebar.tsx.md#interface-FactorySidebar) | function | ×1 | ×2 | The factory overview of the brainstorm's repository, read only while `isShown`. | `src/frontend/features/factory/panel/FactorySidebar.tsx:103-145` |
| [`OpenAgentWindow`](panel/agentWindow.ts.md#interface-OpenAgentWindow) | type | ×1 | ×1 | Takes the factory's handle of the agent: `coder:&lt;taskId>`, `orchestrator:&lt;waveId>`, ... | `src/frontend/features/factory/panel/agentWindow.ts:10` |
| [`OverviewActions`](panel/BrainstormCards.tsx.md#interface-OverviewActions) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:34-42` |
| [`OverviewCard`](panel/brainstormOverview.ts.md#interface-OverviewCard) | type | ×1 | ×2 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:103` |
| [`PlanDiscussion`](panel/BrainstormDocument.tsx.md#interface-PlanDiscussion) | interface | ×1 | ×2 | The chat a document is discussed with. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:29-33` |
| [`RefusalNotice`](panel/BrainstormCards.tsx.md#interface-RefusalNotice) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:405-412` |
| [`SessionFactory`](panel/useSessionWaves.ts.md#interface-SessionFactory) | interface | ×1 | ×5 |  | `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` |
| [`SlimTreeContext`](panel/PlanTree.tsx.md#interface-SlimTreeContext) | constant | ×1 | ×2 | Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways. | `src/frontend/features/factory/panel/PlanTree.tsx:52` |
| [`SpecificationDetails`](panel/BrainstormDocument.tsx.md#interface-SpecificationDetails) | function | ×1 | ×1 | What a specification asks for and the work on it, its texts edited in place. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:181-193` |
| [`SpecificationLine`](panel/brainstormOverview.ts.md#interface-SpecificationLine) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:37-47` |
| [`WaveAnalytics`](panel/WaveAnalytics.tsx.md#interface-WaveAnalytics) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/WaveAnalytics.tsx:58-88` |
| [`isOwnedBy`](panel/brainstormOverview.ts.md#interface-isOwnedBy) | constant | ×1 | ×1 | Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none. | `src/frontend/features/factory/panel/brainstormOverview.ts:106-107` |
| [`useBrainstorm`](panel/useBrainstorm.ts.md#interface-useBrainstorm) | function | ×1 | ×1 | The brainstorm of `brainstormRef`, kept current while it shows; hidden, or after a failed read, the last answer stays. | `src/frontend/features/factory/panel/useBrainstorm.ts:48-107` |
| [`useCardRuns`](panel/cardRuns.ts.md#interface-useCardRuns) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/cardRuns.ts:15-39` |
| [`usePlanPages`](panel/usePlanPages.ts.md#interface-usePlanPages) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/usePlanPages.ts:23-42` |
| [`useSessionWaves`](panel/useSessionWaves.ts.md#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi… | `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` |
| [`useSetupQuestion`](panel/setup/useSetupQuestion.ts.md#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-38` |

**`isWaveFinal`** · `src/frontend/features/factory/panel/waveTone.ts:5` · constant · ×6 files · ×8 uses

```ts
export const isWaveFinal
```

**`DocumentTarget`** · `src/frontend/features/factory/panel/brainstormDocument.ts:9-14` · interface · ×4 files · ×5 uses

```ts
export interface DocumentTarget
```

`documentId` is the id of a card, or of a wave or task, which has no document.

**`OVERVIEW_TAB`** · `src/frontend/features/factory/panel/brainstormDocument.ts:5` · constant · ×4 files · ×7 uses

```ts
export const OVERVIEW_TAB
```

**`waveTone`** · `src/frontend/features/factory/panel/waveTone.ts:7-12` · function · ×4 files · ×3 uses

```ts
export function waveTone(wave: FactoryWaveRow): StatusTone
```

**`DocumentTab`** · `src/frontend/features/factory/panel/brainstormDocument.ts:7` · type · ×3 files · ×4 uses

```ts
export type DocumentTab
```

OVERVIEW_TAB or a specification's record id.

**`DocumentView`** · `src/frontend/features/factory/panel/brainstormDocument.ts:15` · type · ×3 files · ×4 uses

```ts
export type DocumentView
```

**`FactorySetupDialog`** · `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` · function · ×3 files · ×3 uses

```tsx
export function FactorySetupDialog({ repo, open, onClose, onSaved, dismiss }: FactorySetupDialogProps)
```

**`PlanCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:78-102` · interface · ×3 files · ×6 uses

```ts
export interface PlanCard extends CardBase
```

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:15-17` · function · ×3 files · ×3 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

Null where there is no place to open an agent's page, as on the phone.

**`AGENT_VIEW`** · `src/frontend/features/factory/panel/agentWindow.ts:7` · constant · ×2 files · ×3 uses

```ts
export const AGENT_VIEW
```

The kind under which an agent's page is known to the snap views.

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:12` · constant · ×2 files · ×4 uses

```ts
export const AgentWindowContext
```

**`ConventionalTitle`** · `src/frontend/features/factory/panel/PlanTree.tsx:343-351` · function · ×2 files · ×2 uses

```tsx
export function ConventionalTitle({ title, className }: { title: string; className?: string })
```

A conventional commit title with its scope, else its type, as a tag.

**`FactoryGraphPage`** · `src/frontend/features/factory/panel/FactoryGraphPage.tsx:18-51` · function · ×2 files · ×2 uses

```tsx
export function FactoryGraphPage({ brainstormRef, origin, ownIds, isShown, onOpenItem, viewSwitch }: {
  brainstormRef: BrainstormRef
  origin: string | null
  /** The ids the page's session owns records as. */
  ownIds: readonly string[]
  isShown: boolean
  onOpenItem: (target: DocumentTarget, title: string) => void
  /** Leads back to what the graph is a view of. */
  viewSwitch?: ReactNode
})
```

**`AgentLine`** · `src/frontend/features/factory/panel/AgentLine.tsx:25-38` · function · ×1 files · ×1 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen, size = "dense" }: AgentLineProps): ReactNode
```

**`BrainstormData`** · `src/frontend/features/factory/panel/useBrainstorm.ts:14-32` · interface · ×1 files · ×1 uses

```ts
export interface BrainstormData
```

**`FactoryDocs`** · `src/frontend/features/factory/panel/FactoryDocs.tsx:121-135` · function · ×1 files · ×1 uses

```tsx
export function FactoryDocs({ repo, shownPart, onOpenPart }: { repo: string; shownPart: string | null; onOpenPart: (role: MapViewRole, name: string) => void })
```

`onOpenPart` gets the role whose view holds the part.

**`FactoryItemPage`** · `src/frontend/features/factory/panel/FactoryItemPage.tsx:44-146` · function · ×1 files · ×1 uses

```tsx
export function FactoryItemPage({ brainstormRef, origin, itemId, tab, view, onSelectTab, onSelectView, isShown, discussion, onOpenItem, onShowDecision }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, wave or task. */
  itemId: string
  tab: DocumentTab
  view: DocumentView
  /** Shows the document on `tab`. */
  onSelectTab: (tab: DocumentTab) => void
  onSelectView: (view: DocumentView) => void
  isShown: boolean
  discussion: PlanDiscussion | null
  onOpenItem: (target: DocumentTarget, title: string) => void
  onShowDecision: (decisionId: string) => void
})
```

**`FactorySetupForm`** · `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` · function · ×1 files · ×1 uses

```tsx
export function FactorySetupForm({ repo, onSaved, dismiss }: FactorySetupFormProps)
```

**`FactorySidebar`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:103-145` · function · ×1 files · ×2 uses

```tsx
export function FactorySidebar({ brainstormRef, isFactorySession, firstScope, origin, otherOwnIds = NO_IDS, isShown, error = null, planHere, ...items }: {
  brainstormRef: BrainstormRef
  /** Whether the session has plans or waves of its own; else the repository's plans show in full. */
  isFactorySession: boolean
  /** Whose plans show until the user switches; else what they last switched to. */
  firstScope?: PlanScope
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  /** Further ids the session's records and tasks may carry as their owner. */
  otherOwnIds?: readonly string[]
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
} & Pick<FactoryBrainstormProps, "onOpenItem" | "selectedId" | "revealDecisionId" | "onRevealed">)
```

The factory overview of the brainstorm's repository, read only while `isShown`.

**`OpenAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:10` · type · ×1 files · ×1 uses

```ts
export type OpenAgentWindow
```

Takes the factory's handle of the agent: `coder:<taskId>`, `orchestrator:<waveId>`, ...

**`OverviewActions`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:34-42` · interface · ×1 files · ×1 uses

```tsx
export interface OverviewActions
```

**`OverviewCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:103` · type · ×1 files · ×2 uses

```ts
export type OverviewCard
```

**`PlanDiscussion`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:29-33` · interface · ×1 files · ×2 uses

```tsx
export interface PlanDiscussion
```

The chat a document is discussed with.

**`RefusalNotice`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:405-412` · function · ×1 files · ×1 uses

```tsx
export function RefusalNotice({ refusal, onDismiss }: { refusal: string; onDismiss: () => void })
```

**`SessionFactory`** · `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` · interface · ×1 files · ×5 uses

```ts
export interface SessionFactory
```

**`SlimTreeContext`** · `src/frontend/features/factory/panel/PlanTree.tsx:52` · constant · ×1 files · ×2 uses

```tsx
export const SlimTreeContext
```

Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways.

**`SpecificationDetails`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:181-193` · function · ×1 files · ×1 uses

```tsx
export function SpecificationDetails({ line, actions }: { line: SpecificationLine; actions: OverviewActions })
```

What a specification asks for and the work on it, its texts edited in place.

**`SpecificationLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:37-47` · interface · ×1 files · ×1 uses

```ts
export interface SpecificationLine
```

**`WaveAnalytics`** · `src/frontend/features/factory/panel/WaveAnalytics.tsx:58-88` · function · ×1 files · ×2 uses

```tsx
export function WaveAnalytics({ waves }: { waves: Wave[] }): ReactNode
```

**`isOwnedBy`** · `src/frontend/features/factory/panel/brainstormOverview.ts:106-107` · constant · ×1 files · ×1 uses

```ts
export const isOwnedBy
```

Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none.

**`useBrainstorm`** · `src/frontend/features/factory/panel/useBrainstorm.ts:48-107` · function · ×1 files · ×1 uses

```ts
export function useBrainstorm(brainstormRef: BrainstormRef | null, origin: string | null, isShown = true): BrainstormData
```

The brainstorm of `brainstormRef`, kept current while it shows; hidden, or after a failed read, the last answer stays.

- Changes run as the session `origin`; the factory refuses one without it
- An add or edit settles once the brainstorm was read again, a purge with its call; each rejects as its call did

**`useCardRuns`** · `src/frontend/features/factory/panel/cardRuns.ts:15-39` · function · ×1 files · ×1 uses

```ts
export function useCardRuns(): CardRuns
```

**`usePlanPages`** · `src/frontend/features/factory/panel/usePlanPages.ts:23-42` · function · ×1 files · ×1 uses

```ts
export function usePlanPages(brainstormRef: BrainstormRef | null, origin: string | null, isShown: boolean)
```

**`useSessionWaves`** · `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi session, reads nothing.

**`useSetupQuestion`** · `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-38` · function · ×1 files · ×1 uses

```ts
export function useSetupQuestion(repo: string)
```
