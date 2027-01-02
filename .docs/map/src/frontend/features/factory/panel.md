# `src/frontend/features/factory/panel`

The agent factory's views in the app: plans and their progress, decisions awaiting the user, and analytics.

The agent factory has coding agents work in the background; these views are where its owner follows that work, answers and corrects the agents, sets a repository up and sees where money and time went. A wave is a batch of tasks built and merged together, and a brainstorm is the factory's record of plans, ideas, questions and decisions. The coding-agent tab shows most of these views, and the app shell and the other factory screens use parts of them.

The factory's tree (`FactorySidebar.tsx`) groups what waits for the owner, what is being built, what comes next and what landed since the last look, and an entry opens as a page beside the tab (`FactoryItemPage.tsx`). `usePlanPages.ts` reads the repository's brainstorm through `useBrainstorm.ts` for the tree, the graph of plans and these pages, and plain TypeScript models (`brainstormOverview.ts`, then `factoryList.ts`, `brainstormDocument.ts` and `decideInbox.ts`) turn it into cards, groups, documents and open decisions, which the components draw. A plan's group and state follow the factory's own judgement in the answer's work graph rather than one derived here, and a task's shown state and its look in the tree come from `taskLook.ts`, which the other factory screens use too. The owner's changes go back under the session the view belongs to, without which the factory refuses them, and an editor never overwrites a text someone else changed meanwhile (`BrainstormRecords.tsx`). Unsent answers to questions and corrections are kept as drafts in browser storage until sent or cleared. A failed read of the brainstorm keeps the last answer and reports why.

## Boundaries

- The coding-agent feature (`features/pi`) and the shared thread feature (`features/threads`) may import this directory but not the rest of `features/factory` (src/frontend/eslint.config.mjs)

## Where to change

- Which group of the tree, card or status a plan, idea, goal or task gets: `src/frontend/features/factory/panel/brainstormOverview.ts`, `src/frontend/features/factory/panel/factoryList.ts`, `src/frontend/features/factory/panel/fastLaneCards.ts`, `src/frontend/features/factory/panel/planGoals.ts`, `src/frontend/features/factory/panel/taskLook.ts`
- Add a section to a plan or idea page (needs a heading and its content): `src/frontend/features/factory/panel/BrainstormDocument.tsx`, `src/frontend/features/factory/panel/brainstormDocument.ts`
- How the user answers, edits or deletes a brainstorm item: `src/frontend/features/factory/panel/BrainstormRecords.tsx`, `src/frontend/features/factory/panel/useBrainstorm.ts`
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
| [`BrainstormDocument.tsx`](panel/BrainstormDocument.tsx.md)       | Full pages for a brainstorm idea, a plan and a plan's goal, with texts edited in place and the work on them. |
| [`BrainstormRecords.tsx`](panel/BrainstormRecords.tsx.md)         | The editable pieces of the brainstorm's records that the factory's tree and pages share. An editor never overwrites a… |
| [`DecideInbox.tsx`](panel/DecideInbox.tsx.md)                     | Inbox in the factory panel of what waits on the owner; a row expands to answer it, approve it or open its plan |
| [`DecidedForYou.tsx`](panel/DecidedForYou.tsx.md)                 | List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction |
| [`FactoryDocs.tsx`](panel/FactoryDocs.tsx.md)                     | Page showing how much of the repository's map an orchestrator or coder agent loads, with token counts and texts |
| [`FactoryGraphPage.tsx`](panel/FactoryGraphPage.tsx.md)           | Page with the graph of all of a repository's plans and the links between them. |
| [`FactoryItemPage.tsx`](panel/FactoryItemPage.tsx.md)             | Page of one plan, idea, wave or task of the factory: its document and state, or its plan's tree or graph |
| [`FactoryRelease.tsx`](panel/FactoryRelease.tsx.md)               | Shows that the running factory is behind its master branch, with a button to promote it |
| [`FactorySidebar.tsx`](panel/FactorySidebar.tsx.md)               | The factory overview in a sidebar: ideas, plans and fast-lane tasks, what to decide and what was decided |
| [`FactoryTree.tsx`](panel/FactoryTree.tsx.md)                     | The rows of the factory's tree: a plan with the tree of its work below it, an idea and a fast-lane task. Each says its… |
| [`InsightBlockers.tsx`](panel/InsightBlockers.tsx.md)             | Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log |
| [`InsightCharts.tsx`](panel/InsightCharts.tsx.md)                 | Charts and small shared parts of the factory's analytics page: bars, box plots, stacked bars and a trend |
| [`InsightContext.tsx`](panel/InsightContext.tsx.md)               | Analytics views of what fills each agent role's context and what orchestrating the work costs |
| [`InsightHandOvers.tsx`](panel/InsightHandOvers.tsx.md)           | Table on the factory's analytics page of how agents' result hand-overs went, per role |
| [`InsightRuntime.tsx`](panel/InsightRuntime.tsx.md)               | Analytics views of where the factory's running time went and how many agents worked in parallel |
| [`InsightSpecifications.tsx`](panel/InsightSpecifications.tsx.md) | Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took |
| [`InsightStandstills.tsx`](panel/InsightStandstills.tsx.md)       | Analytics section on how long waves stood still while nobody was asked, by week, plan and cause |
| [`InsightSummary.tsx`](panel/InsightSummary.tsx.md)               | The top of the factory's analytics page: what got better or worse in the recent waves |
| [`InsightSwimlanes.tsx`](panel/InsightSwimlanes.tsx.md)           | Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role |
| [`NodeDetails.tsx`](panel/NodeDetails.tsx.md)                     | What is known of the work on a plan, goal or task, in two parts for its page: where it stands, and the figures, links,… |
| [`PlanTree.tsx`](panel/PlanTree.tsx.md)                           | Draws the tree of a plan card: its header, branches, tasks and agents with figures or a timeline |
| [`UnloadedPlan.tsx`](panel/UnloadedPlan.tsx.md)                   | Loads an ended plan once a view opens it, and shows the loading state or the failure in its place |
| [`WaveAnalytics.tsx`](panel/WaveAnalytics.tsx.md)                 | The factory's analytics page: where money and time went, for all waves or a single one |
| [`agentWindow.ts`](panel/agentWindow.ts.md)                       | The context through which any view below the app shell opens a factory agent's page |
| [`brainstormDocument.ts`](panel/brainstormDocument.ts.md)         | Models the page of one brainstorm idea or plan: its headings and its merged question, decision and foreign-spec lists. |
| [`brainstormOverview.ts`](panel/brainstormOverview.ts.md)         | The model of the factory overview: every idea and plan of a brainstorm as a card in one section. |
| [`cardRuns.ts`](panel/cardRuns.ts.md)                             | Runs the owner's actions on a factory card and keeps a failure's message with that card |
| [`decideInbox.ts`](panel/decideInbox.ts.md)                       | Collects the open brainstorm questions and unapproved plans that wait on the owner into one ordered list |
| [`decisionsByNodeId.ts`](panel/decisionsByNodeId.ts.md)           | Hook giving the owner's open decisions by plan graph node without changing identity needlessly |
| [`factoryList.ts`](panel/factoryList.ts.md)                       | The groups of the factory's tree: which plan, idea or fast-lane task stands where, each once. |
| [`fastLaneCards.ts`](panel/fastLaneCards.ts.md)                   | Turns factory tasks started outside a plan into cards of the Building, Landed and Parked sections. |
| [`mapAgentView.ts`](panel/mapAgentView.ts.md)                     | Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts |
| [`planChangelog.ts`](panel/planChangelog.ts.md)                   | What the repository's changelog says of one plan. Its entries name their plan, while their titles are free text. |
| [`planGoals.ts`](panel/planGoals.ts.md)                           | The goals of a plan as the tree, the plan's page and a goal's own page show them: each specification with the wave that… |
| [`planStatus.ts`](panel/planStatus.ts.md)                         | What the brainstorm graph says by itself: the looks of a record no work node speaks for, and the entry of an agent's… |
| [`sortableTable.tsx`](panel/sortableTable.tsx.md)                 | Shared cell styles, sortable column headers and row sorting for the factory's analytics tables |
| [`taskLook.ts`](panel/taskLook.ts.md)                             | Which state a factory task shows, whether that one is final, and how it looks in the factory's tree. |
| [`useBrainstorm.ts`](panel/useBrainstorm.ts.md)                   | Loads a repository's brainstorm, keeps it current and sends the owner's additions, edits and deletions. |
| [`useFastLaneTasks.ts`](panel/useFastLaneTasks.ts.md)             | Gives the Plans tab a repository's fast-lane factory tasks and the time they were read. |
| [`useLastLook.ts`](panel/useLastLook.ts.md)                       | When the owner last looked at a factory list, so that it can tell what landed since. Kept per device. |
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
- [`src/frontend/features/threads/`](../threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`shownState`](panel/taskLook.ts.md#interface-shownState) | function | ×6 | ×13 | The state the screens show for `task`: `interrupted` before any other, `starting` until it has one. | `src/frontend/features/factory/panel/taskLook.ts:6-9` |
| [`FINISHED_STATES`](panel/taskLook.ts.md#interface-FINISHED_STATES) | constant | ×5 | ×5 |  | `src/frontend/features/factory/panel/taskLook.ts:16` |
| [`isWaveFinal`](panel/waveTone.ts.md#interface-isWaveFinal) | constant | ×5 | ×7 |  | `src/frontend/features/factory/panel/waveTone.ts:5` |
| [`FactorySetupDialog`](panel/setup/FactorySetupDialog.tsx.md#interface-FactorySetupDialog) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` |
| [`knownState`](panel/taskLook.ts.md#interface-knownState) | function | ×3 | ×3 | `unknown` for a state this frontend does not know. | `src/frontend/features/factory/panel/taskLook.ts:12-14` |
| [`waveTone`](panel/waveTone.ts.md#interface-waveTone) | function | ×3 | ×2 |  | `src/frontend/features/factory/panel/waveTone.ts:7-12` |
| [`AGENT_VIEW`](panel/agentWindow.ts.md#interface-AGENT_VIEW) | constant | ×2 | ×3 | The kind under which an agent's page is known to the snap views. | `src/frontend/features/factory/panel/agentWindow.ts:7` |
| [`AgentWindowContext`](panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/agentWindow.ts:12` |
| [`useAgentWindow`](panel/agentWindow.ts.md#interface-useAgentWindow) | function | ×2 | ×2 | Null where there is no place to open an agent's page, as on the phone. | `src/frontend/features/factory/panel/agentWindow.ts:15-17` |
| [`FactoryDocs`](panel/FactoryDocs.tsx.md#interface-FactoryDocs) | function | ×1 | ×1 | `onOpenPart` gets the role whose view holds the part. | `src/frontend/features/factory/panel/FactoryDocs.tsx:121-135` |
| [`FactoryGraphPage`](panel/FactoryGraphPage.tsx.md#interface-FactoryGraphPage) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/FactoryGraphPage.tsx:24-64` |
| [`FactoryItemPage`](panel/FactoryItemPage.tsx.md#interface-FactoryItemPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryItemPage.tsx:28-91` |
| [`FactorySetupForm`](panel/setup/FactorySetupForm.tsx.md#interface-FactorySetupForm) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` |
| [`FactorySidebar`](panel/FactorySidebar.tsx.md#interface-FactorySidebar) | function | ×1 | ×2 | The tree of the brainstorm's repository, read only while `isShown`. | `src/frontend/features/factory/panel/FactorySidebar.tsx:60-95` |
| [`FactoryViewOf`](panel/usePlanPages.ts.md#interface-FactoryViewOf) | type | ×1 | ×1 | What the factory view was opened for: its plans show in full at first, a session's own ones alone. | `src/frontend/features/factory/panel/usePlanPages.ts:22` |
| [`PlanDiscussion`](panel/BrainstormDocument.tsx.md#interface-PlanDiscussion) | interface | ×1 | ×2 | The chat a document is discussed with. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:34-38` |
| [`SessionFactory`](panel/useSessionWaves.ts.md#interface-SessionFactory) | interface | ×1 | ×6 |  | `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` |
| [`WaveAnalytics`](panel/WaveAnalytics.tsx.md#interface-WaveAnalytics) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/WaveAnalytics.tsx:55-85` |
| [`useSessionWaves`](panel/useSessionWaves.ts.md#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi… | `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` |
| [`useSetupQuestion`](panel/setup/useSetupQuestion.ts.md#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-38` |

**`shownState`** · `src/frontend/features/factory/panel/taskLook.ts:6-9` · function · ×6 files · ×13 uses

```ts
export function shownState(task: { state: string | null; interrupted: boolean }): FactoryShownState
```

The state the screens show for `task`: `interrupted` before any other, `starting` until it has one.

**`FINISHED_STATES`** · `src/frontend/features/factory/panel/taskLook.ts:16` · constant · ×5 files · ×5 uses

```ts
export const FINISHED_STATES: readonly FactoryShownState[]
```

**`isWaveFinal`** · `src/frontend/features/factory/panel/waveTone.ts:5` · constant · ×5 files · ×7 uses

```ts
export const isWaveFinal
```

**`FactorySetupDialog`** · `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` · function · ×3 files · ×3 uses

```tsx
export function FactorySetupDialog({ repo, open, onClose, onSaved, dismiss }: FactorySetupDialogProps)
```

**`knownState`** · `src/frontend/features/factory/panel/taskLook.ts:12-14` · function · ×3 files · ×3 uses

```ts
export function knownState(state: string): FactoryShownState
```

`unknown` for a state this frontend does not know.

**`waveTone`** · `src/frontend/features/factory/panel/waveTone.ts:7-12` · function · ×3 files · ×2 uses

```ts
export function waveTone(wave: FactoryWaveRow): StatusTone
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

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:15-17` · function · ×2 files · ×2 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

Null where there is no place to open an agent's page, as on the phone.

**`FactoryDocs`** · `src/frontend/features/factory/panel/FactoryDocs.tsx:121-135` · function · ×1 files · ×1 uses

```tsx
export function FactoryDocs({ repo, shownPart, onOpenPart }: { repo: string; shownPart: string | null; onOpenPart: (role: MapViewRole, name: string) => void })
```

`onOpenPart` gets the role whose view holds the part.

**`FactoryGraphPage`** · `src/frontend/features/factory/panel/FactoryGraphPage.tsx:24-64` · function · ×1 files · ×2 uses

```tsx
export function FactoryGraphPage({ brainstormRef, viewOf, origin, ownIds, openItemId, isShown, onOpenItem }: {
  brainstormRef: BrainstormRef
  viewOf: FactoryViewOf
  origin: string | null
  /** The ids the session owns records as; null for one without plans or waves. */
  ownIds: ReadonlySet<string> | null
  /** The entry whose page is open. */
  openItemId: string | null
  isShown: boolean
  onOpenItem: (id: string, title: string) => void
}): ReactNode
```

**`FactoryItemPage`** · `src/frontend/features/factory/panel/FactoryItemPage.tsx:28-91` · function · ×1 files · ×1 uses

```tsx
export function FactoryItemPage({ brainstormRef, origin, itemId, isShown, discussion, onOpenItem }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, goal, wave or task. */
  itemId: string
  isShown: boolean
  discussion: PlanDiscussion | null
  onOpenItem: (id: string, title: string) => void
})
```

**`FactorySetupForm`** · `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` · function · ×1 files · ×1 uses

```tsx
export function FactorySetupForm({ repo, onSaved, dismiss }: FactorySetupFormProps)
```

**`FactorySidebar`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:60-95` · function · ×1 files · ×2 uses

```tsx
export function FactorySidebar({ brainstormRef, viewOf, ownIds, origin, isShown, error = null, planHere, onOpenAnalytics, ...items }: FactoryListProps & {
  brainstormRef: BrainstormRef
  viewOf: FactoryViewOf
  /** The ids the session owns records and tasks as; null for one without plans or waves, which gets no Local. */
  ownIds: ReadonlySet<string> | null
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
  onOpenAnalytics: () => void
})
```

The tree of the brainstorm's repository, read only while `isShown`.

**`FactoryViewOf`** · `src/frontend/features/factory/panel/usePlanPages.ts:22` · type · ×1 files · ×1 uses

```ts
export type FactoryViewOf
```

What the factory view was opened for: its plans show in full at first, a session's own ones alone.

**`PlanDiscussion`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:34-38` · interface · ×1 files · ×2 uses

```tsx
export interface PlanDiscussion
```

The chat a document is discussed with.

**`SessionFactory`** · `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` · interface · ×1 files · ×6 uses

```ts
export interface SessionFactory
```

**`WaveAnalytics`** · `src/frontend/features/factory/panel/WaveAnalytics.tsx:55-85` · function · ×1 files · ×2 uses

```tsx
export function WaveAnalytics({ waves }: { waves: Wave[] }): ReactNode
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
