# `src/frontend/features/factory/panel`

?

## Parent

- [`src/frontend/features/factory/`](../factory.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`planGraph/`](panel/planGraph.md)                                | ? |
| [`setup/`](panel/setup.md)                                        | ? |
| [`AgentLine.tsx`](panel/AgentLine.tsx.md)                         | One-line row for a factory agent (role, name, tier, tokens, cost) that opens the agent on click |
| [`BrainstormCards.tsx`](panel/BrainstormCards.tsx.md)             | Draws the Plans view's idea and plan cards and the editable record pieces that brainstorm documents reuse. |
| [`BrainstormDocument.tsx`](panel/BrainstormDocument.tsx.md)       | Full page for one brainstorm idea or plan, with its texts, questions, specifications and work |
| [`DecideInbox.tsx`](panel/DecideInbox.tsx.md)                     | Inbox in the factory panel of what waits on the owner; a row expands to its answer control or a link to the plan. |
| [`DecidedForYou.tsx`](panel/DecidedForYou.tsx.md)                 | List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction. |
| [`FactoryDocs.tsx`](panel/FactoryDocs.tsx.md)                     | The agent docs page: what an agent of the chosen role loads of the repository's map, as a directory tree with token… |
| [`FactoryGraphPage.tsx`](panel/FactoryGraphPage.tsx.md)           | The graph of a repository's plans with the links between them, opened from the factory overview's head. |
| [`FactoryItemPage.tsx`](panel/FactoryItemPage.tsx.md)             | The page of one entry of the factory overview, a plan, idea, wave or task: its document and state, or its plan's tree… |
| [`FactoryRelease.tsx`](panel/FactoryRelease.tsx.md)               | Shows that the running factory is behind its master branch, with a button to promote it |
| [`FactorySidebar.tsx`](panel/FactorySidebar.tsx.md)               | The factory overview of a session: plans as a list or graph, what to decide and what was decided |
| [`InsightBlockers.tsx`](panel/InsightBlockers.tsx.md)             | Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log |
| [`InsightCharts.tsx`](panel/InsightCharts.tsx.md)                 | Charts and small shared parts of the factory's analytics page: bars, box plots, stacked bars and a trend |
| [`InsightContext.tsx`](panel/InsightContext.tsx.md)               | Analytics views of what fills each agent role's context and what orchestrating the work costs |
| [`InsightHandOvers.tsx`](panel/InsightHandOvers.tsx.md)           | The analytics page's hand-overs (contract hand-over-figures): per role, how the turns that hand over a result went. |
| [`InsightRuntime.tsx`](panel/InsightRuntime.tsx.md)               | Analytics views of where the factory's running time went and how many agents worked in parallel |
| [`InsightSpecifications.tsx`](panel/InsightSpecifications.tsx.md) | Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took |
| [`InsightStandstills.tsx`](panel/InsightStandstills.tsx.md)       | The analytics page's standstills: how long waves stood still while nobody was asked, per week, then per plan and cause.… |
| [`InsightSummary.tsx`](panel/InsightSummary.tsx.md)               | The top of the factory's analytics page: what got better or worse in the recent waves |
| [`InsightSwimlanes.tsx`](panel/InsightSwimlanes.tsx.md)           | Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role |
| [`PlanTree.tsx`](panel/PlanTree.tsx.md)                           | Draws the tree of a plan card: its header, branches, tasks and agents with figures or a timeline |
| [`UnloadedPlan.tsx`](panel/UnloadedPlan.tsx.md)                   | Loads an ended plan once a view opens it, and shows the loading state or the failure in its place |
| [`WaveAnalytics.tsx`](panel/WaveAnalytics.tsx.md)                 | The factory's analytics page: where money and time went, for all waves or a single one |
| [`agentWindow.ts`](panel/agentWindow.ts.md)                       | The context through which any view below the app shell opens a factory agent's page |
| [`brainstormDocument.ts`](panel/brainstormDocument.ts.md)         | Builds the readable page of one brainstorm idea or plan: its tabs, headings and merged question and decision lists |
| [`brainstormOverview.ts`](panel/brainstormOverview.ts.md)         | The model of the factory overview: every idea and plan of a brainstorm as a card in one section |
| [`cardRuns.ts`](panel/cardRuns.ts.md)                             | Runs the owner's changes of a brainstorm card and keeps a failed one's message with the card until dismissed or a later… |
| [`decideInbox.ts`](panel/decideInbox.ts.md)                       | Collects everything waiting for the owner's decision into one ordered inbox for the Factory sidebar |
| [`decisionsByNodeId.ts`](panel/decisionsByNodeId.ts.md)           | The owner's open decisions by the node of the plan graph they belong to. |
| [`fastLaneCards.ts`](panel/fastLaneCards.ts.md)                   | Turns factory tasks started outside a plan into cards of the Plans tab's Building and Landed sections |
| [`mapAgentView.ts`](panel/mapAgentView.ts.md)                     | Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts |
| [`planTree.ts`](panel/planTree.ts.md)                             | Builds the tree of a plan card from the brainstorm graph: branches, tasks, agents and their figures |
| [`sortedByValue.ts`](panel/sortedByValue.ts.md)                   | Sorts table rows by one value, ascending or descending, for the Factory sidebar's tables. |
| [`useBrainstorm.ts`](panel/useBrainstorm.ts.md)                   | Loads a factory session's brainstorm, keeps it current and sends the owner's additions, edits and deletions. |
| [`useFastLaneTasks.ts`](panel/useFastLaneTasks.ts.md)             | Gives the Plans tab a repository's fast-lane factory tasks and the time they were read. |
| [`usePlanPages.ts`](panel/usePlanPages.ts.md)                     | What the pages of the factory (./FactoryItemPage, ./FactoryGraphPage) read of a repository's brainstorm: its cards, the… |
| [`useSessionWaves.ts`](panel/useSessionWaves.ts.md)               | Loads the factory work of one agent session: its waves as rows, active agents, cost and brainstorm |
| [`waveAnalytics.ts`](panel/waveAnalytics.ts.md)                   | Defines the columns, cell texts and sorting of the table showing what each agent of a factory wave used and cost. |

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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentTab`](panel/brainstormDocument.ts.md#interface-DocumentTab) | type | ×3 | ×4 | OVERVIEW_TAB or a specification's record id. | `src/frontend/features/factory/panel/brainstormDocument.ts:7` |
| [`DocumentView`](panel/brainstormDocument.ts.md#interface-DocumentView) | type | ×3 | ×4 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:15` |
| [`FactorySetupDialog`](panel/setup/FactorySetupDialog.tsx.md#interface-FactorySetupDialog) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` |
| [`AGENT_VIEW`](panel/agentWindow.ts.md#interface-AGENT_VIEW) | constant | ×2 | ×3 | The kind under which an agent's page is known to the snap views. | `src/frontend/features/factory/panel/agentWindow.ts:7` |
| [`AgentWindowContext`](panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/agentWindow.ts:12` |
| [`DocumentTarget`](panel/brainstormDocument.ts.md#interface-DocumentTarget) | interface | ×2 | ×2 | `documentId` is the id of a card, or of a wave or task, which has no document. | `src/frontend/features/factory/panel/brainstormDocument.ts:9-14` |
| [`OVERVIEW_TAB`](panel/brainstormDocument.ts.md#interface-OVERVIEW_TAB) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:5` |
| [`useAgentWindow`](panel/agentWindow.ts.md#interface-useAgentWindow) | function | ×2 | ×2 | Null where there is no place to open an agent's page, as on the phone. | `src/frontend/features/factory/panel/agentWindow.ts:15-17` |
| [`AgentLine`](panel/AgentLine.tsx.md#interface-AgentLine) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/AgentLine.tsx:25-38` |
| [`FactoryGraphPage`](panel/FactoryGraphPage.tsx.md#interface-FactoryGraphPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryGraphPage.tsx:19-54` |
| [`FactoryItemPage`](panel/FactoryItemPage.tsx.md#interface-FactoryItemPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryItemPage.tsx:45-154` |
| [`FactorySetupForm`](panel/setup/FactorySetupForm.tsx.md#interface-FactorySetupForm) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` |
| [`FactorySidebar`](panel/FactorySidebar.tsx.md#interface-FactorySidebar) | function | ×1 | ×2 | The factory overview of the brainstorm's repository, read only while `isShown`. | `src/frontend/features/factory/panel/FactorySidebar.tsx:104-142` |
| [`OpenAgentWindow`](panel/agentWindow.ts.md#interface-OpenAgentWindow) | type | ×1 | ×1 | Takes the factory's handle of the agent: `coder:&lt;taskId>`, `orchestrator:&lt;waveId>`, ... | `src/frontend/features/factory/panel/agentWindow.ts:10` |
| [`PlanDiscussion`](panel/BrainstormDocument.tsx.md#interface-PlanDiscussion) | interface | ×1 | ×2 | The chat a document is discussed with. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:29-33` |
| [`SessionFactory`](panel/useSessionWaves.ts.md#interface-SessionFactory) | interface | ×1 | ×5 |  | `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` |
| [`SlimTreeContext`](panel/PlanTree.tsx.md#interface-SlimTreeContext) | constant | ×1 | ×2 | Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways. | `src/frontend/features/factory/panel/PlanTree.tsx:52` |
| [`WaveAnalytics`](panel/WaveAnalytics.tsx.md#interface-WaveAnalytics) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/WaveAnalytics.tsx:61-91` |
| [`useSessionWaves`](panel/useSessionWaves.ts.md#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi… | `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` |
| [`useSetupQuestion`](panel/setup/useSetupQuestion.ts.md#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` |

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

**`AGENT_VIEW`** · `src/frontend/features/factory/panel/agentWindow.ts:7` · constant · ×2 files · ×3 uses

```ts
export const AGENT_VIEW
```

The kind under which an agent's page is known to the snap views.

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:12` · constant · ×2 files · ×4 uses

```ts
export const AgentWindowContext
```

**`DocumentTarget`** · `src/frontend/features/factory/panel/brainstormDocument.ts:9-14` · interface · ×2 files · ×2 uses

```ts
export interface DocumentTarget
```

`documentId` is the id of a card, or of a wave or task, which has no document.

**`OVERVIEW_TAB`** · `src/frontend/features/factory/panel/brainstormDocument.ts:5` · constant · ×2 files · ×4 uses

```ts
export const OVERVIEW_TAB
```

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:15-17` · function · ×2 files · ×2 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

Null where there is no place to open an agent's page, as on the phone.

**`AgentLine`** · `src/frontend/features/factory/panel/AgentLine.tsx:25-38` · function · ×1 files · ×1 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen, size = "dense" }: AgentLineProps): ReactNode
```

**`FactoryGraphPage`** · `src/frontend/features/factory/panel/FactoryGraphPage.tsx:19-54` · function · ×1 files · ×1 uses

```tsx
export function FactoryGraphPage({ brainstormRef, origin, ownIds, isShown = true, onOpenItem }: {
  brainstormRef: BrainstormRef
  origin: string | null
  /** The ids the page's session owns records as. */
  ownIds: readonly string[]
  isShown?: boolean
  onOpenItem: (target: DocumentTarget, title: string) => void
})
```

**`FactoryItemPage`** · `src/frontend/features/factory/panel/FactoryItemPage.tsx:45-154` · function · ×1 files · ×1 uses

```tsx
export function FactoryItemPage({ brainstormRef, origin, itemId, tab = OVERVIEW_TAB, view = "details", onSelectTab, onSelectView, isShown = true, discussion = null, onOpenItem, onShowDecision }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, wave or task. */
  itemId: string
  tab?: DocumentTab
  view?: DocumentView
  /** Shows the document on `tab`. */
  onSelectTab: (tab: DocumentTab) => void
  onSelectView?: (view: DocumentView) => void
  isShown?: boolean
  discussion?: PlanDiscussion | null
  onOpenItem: (target: DocumentTarget, title: string) => void
  onShowDecision: (decisionId: string) => void
})
```

**`FactorySetupForm`** · `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` · function · ×1 files · ×1 uses

```tsx
export function FactorySetupForm({ repo, onSaved, dismiss }: FactorySetupFormProps)
```

**`FactorySidebar`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:104-142` · function · ×1 files · ×2 uses

```tsx
export function FactorySidebar({ brainstormRef, hasBrainstorm, origin, otherOwnIds = NO_IDS, isShown, error = null, planHere, pages, ...items }: {
  brainstormRef: BrainstormRef
  /** Whether the session itself plans; else the repository's plans show in full. */
  hasBrainstorm: boolean
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  /** Further ids the session's records and tasks may carry as their owner. */
  otherOwnIds?: readonly string[]
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
  /** The buttons of the factory's other pages. */
  pages?: ReactNode
} & Pick<FactoryBrainstormProps, "onOpenItem" | "selectedId" | "revealDecisionId" | "onRevealed">)
```

The factory overview of the brainstorm's repository, read only while `isShown`.

**`OpenAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:10` · type · ×1 files · ×1 uses

```ts
export type OpenAgentWindow
```

Takes the factory's handle of the agent: `coder:<taskId>`, `orchestrator:<waveId>`, ...

**`PlanDiscussion`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:29-33` · interface · ×1 files · ×2 uses

```tsx
export interface PlanDiscussion
```

The chat a document is discussed with.

**`SessionFactory`** · `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` · interface · ×1 files · ×5 uses

```ts
export interface SessionFactory
```

**`SlimTreeContext`** · `src/frontend/features/factory/panel/PlanTree.tsx:52` · constant · ×1 files · ×2 uses

```tsx
export const SlimTreeContext
```

Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways.

**`WaveAnalytics`** · `src/frontend/features/factory/panel/WaveAnalytics.tsx:61-91` · function · ×1 files · ×2 uses

```tsx
export function WaveAnalytics({ waves }: { waves: Wave[] }): ReactNode
```

**`useSessionWaves`** · `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi session, reads nothing.

**`useSetupQuestion`** · `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` · function · ×1 files · ×1 uses

```ts
export function useSetupQuestion(repo: string)
```
