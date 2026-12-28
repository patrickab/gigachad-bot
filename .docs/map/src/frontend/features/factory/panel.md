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
| [`FactoryDocs.tsx`](panel/FactoryDocs.tsx.md)                     | The agent docs page, opened from the factory overview: what an agent of the chosen role loads of the session repo's map… |
| [`FactoryGraphPage.tsx`](panel/FactoryGraphPage.tsx.md)           | The graph of a repository's plans with the links between them, opened from the factory overview's head. |
| [`FactoryItemPage.tsx`](panel/FactoryItemPage.tsx.md)             | The page of one entry of the factory overview (./FactorySidebar): a plan's or idea's document with where the plan… |
| [`FactoryRelease.tsx`](panel/FactoryRelease.tsx.md)               | Shows that the running factory is behind its master branch, with a button to promote it |
| [`FactorySidebar.tsx`](panel/FactorySidebar.tsx.md)               | The factory overview of a session: plans as a list or graph, what to decide and what was decided |
| [`InsightBlockers.tsx`](panel/InsightBlockers.tsx.md)             | Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log |
| [`InsightCharts.tsx`](panel/InsightCharts.tsx.md)                 | Small charts of the factory's analytics page: bars, box plots, stacked bars and a trend |
| [`InsightContext.tsx`](panel/InsightContext.tsx.md)               | Analytics views of what fills each agent role's context and what orchestrating the work costs |
| [`InsightRuntime.tsx`](panel/InsightRuntime.tsx.md)               | Analytics views of where the factory's running time went and how many agents worked in parallel |
| [`InsightSpecifications.tsx`](panel/InsightSpecifications.tsx.md) | Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took |
| [`InsightStandstills.tsx`](panel/InsightStandstills.tsx.md)       | The analytics page's view of standstills: how often and how long waves stood still while nobody was asked (contract… |
| [`InsightSummary.tsx`](panel/InsightSummary.tsx.md)               | The top of the factory's analytics page: what got better or worse in the recent waves |
| [`InsightSwimlanes.tsx`](panel/InsightSwimlanes.tsx.md)           | Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role |
| [`PlanTree.tsx`](panel/PlanTree.tsx.md)                           | Draws the tree of a plan card: its header, branches, tasks and agents with figures or a timeline |
| [`UnloadedPlan.tsx`](panel/UnloadedPlan.tsx.md)                   | Loads an ended plan once a view opens it, and shows the loading state or the failure in its place |
| [`WaveAnalytics.tsx`](panel/WaveAnalytics.tsx.md)                 | The factory's analytics page: where money and time went, for all waves or a single one |
| [`agentWindow.ts`](panel/agentWindow.ts.md)                       | The context through which any view below the app shell opens a factory agent's page |
| [`brainstormDocument.ts`](panel/brainstormDocument.ts.md)         | Builds the readable page of one brainstorm idea or plan: its tabs, headings and merged question and decision lists |
| [`brainstormOverview.ts`](panel/brainstormOverview.ts.md)         | The model of the factory overview: every idea and plan of a brainstorm as a card in one section |
| [`cardRuns.ts`](panel/cardRuns.ts.md)                             | Runs the owner's changes of a brainstorm card and keeps a failed one's message with its card, until it is dismissed or… |
| [`decideInbox.ts`](panel/decideInbox.ts.md)                       | Collects everything waiting for the owner's decision into one ordered inbox for the Factory sidebar |
| [`decisionsByNodeId.ts`](panel/decisionsByNodeId.ts.md)           | The owner's open decisions by the node of the plan graph they belong to, for the overview (./FactorySidebar) and a… |
| [`fastLaneCards.ts`](panel/fastLaneCards.ts.md)                   | Turns factory tasks started outside a plan into cards of the Plans tab's Building and Landed sections |
| [`mapAgentView.ts`](panel/mapAgentView.ts.md)                     | Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts |
| [`planTree.ts`](panel/planTree.ts.md)                             | Builds the tree of a plan card from the brainstorm graph: branches, tasks, agents and their figures |
| [`sortedByValue.ts`](panel/sortedByValue.ts.md)                   | Sorts table rows by one value, ascending or descending, for the Factory sidebar's tables. |
| [`useBrainstorm.ts`](panel/useBrainstorm.ts.md)                   | Loads a factory session's brainstorm, keeps it current and sends the owner's additions, edits and deletions. |
| [`useFastLaneTasks.ts`](panel/useFastLaneTasks.ts.md)             | Gives the Plans tab a repository's fast-lane factory tasks and the time they were read. |
| [`usePlanPages.ts`](panel/usePlanPages.ts.md)                     | What the pages of the factory (./FactoryItemPage, ./FactoryGraphPage) read of a repository's brainstorm: its cards, the… |
| [`useSessionWaves.ts`](panel/useSessionWaves.ts.md)               | Loads the factory work of one agent session: its waves as rows, active agents, cost and brainstorm reference. |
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
| [`DocumentTab`](panel/brainstormDocument.ts.md#interface-DocumentTab) | type | ×3 | ×4 | OVERVIEW_TAB or a specification's record id. | `src/frontend/features/factory/panel/brainstormDocument.ts:12` |
| [`DocumentView`](panel/brainstormDocument.ts.md#interface-DocumentView) | type | ×3 | ×4 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:20` |
| [`FactorySetupDialog`](panel/setup/FactorySetupDialog.tsx.md#interface-FactorySetupDialog) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:20-28` |
| [`AGENT_VIEW`](panel/agentWindow.ts.md#interface-AGENT_VIEW) | constant | ×2 | ×3 | Names the kind of an agent's page, for who asks which agent is on screen. | `src/frontend/features/factory/panel/agentWindow.ts:9` |
| [`AgentWindowContext`](panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/agentWindow.ts:13` |
| [`DocumentTarget`](panel/brainstormDocument.ts.md#interface-DocumentTarget) | interface | ×2 | ×2 | What the panel shows instead of the list: the document of card `documentId` on tab `tab`. | `src/frontend/features/factory/panel/brainstormDocument.ts:14-19` |
| [`OVERVIEW_TAB`](panel/brainstormDocument.ts.md#interface-OVERVIEW_TAB) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:10` |
| [`useAgentWindow`](panel/agentWindow.ts.md#interface-useAgentWindow) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/agentWindow.ts:15-17` |
| [`AgentLine`](panel/AgentLine.tsx.md#interface-AgentLine) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/AgentLine.tsx:19-31` |
| [`FactoryGraphPage`](panel/FactoryGraphPage.tsx.md#interface-FactoryGraphPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryGraphPage.tsx:18-55` |
| [`FactoryItemPage`](panel/FactoryItemPage.tsx.md#interface-FactoryItemPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryItemPage.tsx:48-162` |
| [`FactorySetupForm`](panel/setup/FactorySetupForm.tsx.md#interface-FactorySetupForm) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:28-37` |
| [`FactorySidebar`](panel/FactorySidebar.tsx.md#interface-FactorySidebar) | function | ×1 | ×2 | The factory of `repo` for the session `origin`. | `src/frontend/features/factory/panel/FactorySidebar.tsx:118-155` |
| [`OpenAgentWindow`](panel/agentWindow.ts.md#interface-OpenAgentWindow) | type | ×1 | ×1 |  | `src/frontend/features/factory/panel/agentWindow.ts:11` |
| [`PlanDiscussion`](panel/BrainstormDocument.tsx.md#interface-PlanDiscussion) | interface | ×1 | ×2 | The chat beside the document: who gets its comments, and how a question about it is answered. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:39-43` |
| [`SessionFactory`](panel/useSessionWaves.ts.md#interface-SessionFactory) | interface | ×1 | ×5 | The factory's part of a session's panel. | `src/frontend/features/factory/panel/useSessionWaves.ts:19-32` |
| [`SlimTreeContext`](panel/PlanTree.tsx.md#interface-SlimTreeContext) | constant | ×1 | ×2 | Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways. | `src/frontend/features/factory/panel/PlanTree.tsx:87` |
| [`WaveAnalytics`](panel/WaveAnalytics.tsx.md#interface-WaveAnalytics) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/WaveAnalytics.tsx:89-119` |
| [`useSessionWaves`](panel/useSessionWaves.ts.md#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, as the factory selected and computed it. | `src/frontend/features/factory/panel/useSessionWaves.ts:107-123` |
| [`useSetupQuestion`](panel/setup/useSetupQuestion.ts.md#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` |

**`DocumentTab`** · `src/frontend/features/factory/panel/brainstormDocument.ts:12` · type · ×3 files · ×4 uses

```ts
export type DocumentTab
```

OVERVIEW_TAB or a specification's record id.

**`DocumentView`** · `src/frontend/features/factory/panel/brainstormDocument.ts:20` · type · ×3 files · ×4 uses

```ts
export type DocumentView
```

**`FactorySetupDialog`** · `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:20-28` · function · ×3 files · ×3 uses

```tsx
export function FactorySetupDialog({ repo, open, onClose, onSaved, dismiss }: FactorySetupDialogProps)
```

**`AGENT_VIEW`** · `src/frontend/features/factory/panel/agentWindow.ts:9` · constant · ×2 files · ×3 uses

```ts
export const AGENT_VIEW
```

Names the kind of an agent's page, for who asks which agent is on screen.

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:13` · constant · ×2 files · ×4 uses

```ts
export const AgentWindowContext
```

**`DocumentTarget`** · `src/frontend/features/factory/panel/brainstormDocument.ts:14-19` · interface · ×2 files · ×2 uses

```ts
export interface DocumentTarget
```

What the panel shows instead of the list: the document of card `documentId` on tab `tab`.

**`OVERVIEW_TAB`** · `src/frontend/features/factory/panel/brainstormDocument.ts:10` · constant · ×2 files · ×4 uses

```ts
export const OVERVIEW_TAB
```

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:15-17` · function · ×2 files · ×2 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

**`AgentLine`** · `src/frontend/features/factory/panel/AgentLine.tsx:19-31` · function · ×1 files · ×1 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen }: AgentLineProps): ReactNode
```

**`FactoryGraphPage`** · `src/frontend/features/factory/panel/FactoryGraphPage.tsx:18-55` · function · ×1 files · ×1 uses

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

**`FactoryItemPage`** · `src/frontend/features/factory/panel/FactoryItemPage.tsx:48-162` · function · ×1 files · ×1 uses

```tsx
export function FactoryItemPage({ brainstormRef, origin, itemId, tab = OVERVIEW_TAB, view = "details", onSelectTab, onSelectView, isShown = true, discussion = null, onOpenItem, onShowDecision }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, wave or task. */
  itemId: string
  /** The part of its document that shows. */
  tab?: DocumentTab
  view?: DocumentView
  /** Shows the document on `tab`. */
  onSelectTab: (tab: DocumentTab) => void
  onSelectView?: (view: DocumentView) => void
  isShown?: boolean
  /** The chat a document's selected text is discussed with. */
  discussion?: PlanDiscussion | null
  onOpenItem: (target: DocumentTarget, title: string) => void
  onShowDecision: (decisionId: string) => void
})
```

**`FactorySetupForm`** · `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:28-37` · function · ×1 files · ×1 uses

```tsx
export function FactorySetupForm({ repo, onSaved, dismiss }: FactorySetupFormProps)
```

**`FactorySidebar`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:118-155` · function · ×1 files · ×2 uses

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

The factory of `repo` for the session `origin`.

**`OpenAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:11` · type · ×1 files · ×1 uses

```ts
export type OpenAgentWindow
```

**`PlanDiscussion`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:39-43` · interface · ×1 files · ×2 uses

```tsx
export interface PlanDiscussion
```

The chat beside the document: who gets its comments, and how a question about it is answered.

**`SessionFactory`** · `src/frontend/features/factory/panel/useSessionWaves.ts:19-32` · interface · ×1 files · ×5 uses

```ts
export interface SessionFactory
```

The factory's part of a session's panel.

**`SlimTreeContext`** · `src/frontend/features/factory/panel/PlanTree.tsx:87` · constant · ×1 files · ×2 uses

```tsx
export const SlimTreeContext
```

Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways.

**`WaveAnalytics`** · `src/frontend/features/factory/panel/WaveAnalytics.tsx:89-119` · function · ×1 files · ×2 uses

```tsx
export function WaveAnalytics({ waves }: { waves: Wave[] }): ReactNode
```

**`useSessionWaves`** · `src/frontend/features/factory/panel/useSessionWaves.ts:107-123` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`, as the factory selected and computed it.

- A null `sessionId` reads nothing (`isRead` false), e.g. a thread without an original Pi session
- Kept current while the app tab is in front and the page is visible, also with the panel closed: the top bar shows it too
- Until the first read answers, the answer this browser last stored for the session (`localStorage`)
- A failed read, or one the parser rejects, keeps the last answer and is reported in `error`

**`useSetupQuestion`** · `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` · function · ×1 files · ×1 uses

```ts
export function useSetupQuestion(repo: string)
```
