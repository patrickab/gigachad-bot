# `src/frontend/features/factory/panel`

?

## Parent

- [`src/frontend/features/factory/`](../factory.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`planGraph/`](panel/planGraph.md)                                | ? |
| [`setup/`](panel/setup.md)                                        | ? |
| [`AgentLine.tsx`](panel/AgentLine.tsx.md)                         | One-line row for a factory agent (role, name, tier, tokens, cost) that opens the agent's window on click. |
| [`BrainstormCards.tsx`](panel/BrainstormCards.tsx.md)             | Draws the Plans view's idea and plan cards and the editable record pieces that brainstorm documents reuse. |
| [`BrainstormDocument.tsx`](panel/BrainstormDocument.tsx.md)       | Full page for one brainstorm idea or plan, shown in the factory panel in place of the card list. |
| [`DecideInbox.tsx`](panel/DecideInbox.tsx.md)                     | Inbox in the factory panel of what waits on the owner; a row expands to its answer control or a link to the plan. |
| [`DecidedForYou.tsx`](panel/DecidedForYou.tsx.md)                 | List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction. |
| [`FactoryDocs.tsx`](panel/FactoryDocs.tsx.md)                     | The Factory sidebar's Docs tab (./FactorySidebar.tsx): what an agent of the chosen role loads of the session repo's map… |
| [`FactoryRelease.tsx`](panel/FactoryRelease.tsx.md)               | Indicator in the factory panel that the running factory is behind its master branch, with a button to promote it. |
| [`FactorySidebar.tsx`](panel/FactorySidebar.tsx.md)               | The factory panel of a session, with the Plans view: the brainstorm as cards or graph, its documents and Decide inbox. |
| [`InsightBlockers.tsx`](panel/InsightBlockers.tsx.md)             | Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log |
| [`InsightCharts.tsx`](panel/InsightCharts.tsx.md)                 | Graphical charts for the Factory sidebar's Analytics tab: horizontal bars, bars switchable to box plots, stacked bars… |
| [`InsightContext.tsx`](panel/InsightContext.tsx.md)               | Analytics views of what fills each agent role's context and what orchestrating the work costs |
| [`InsightRuntime.tsx`](panel/InsightRuntime.tsx.md)               | Analytics views of where the factory's running time went and how many agents worked in parallel |
| [`InsightSpecifications.tsx`](panel/InsightSpecifications.tsx.md) | Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took |
| [`InsightStandstills.tsx`](panel/InsightStandstills.tsx.md)       | The Analytics tab's view of standstills: how often and how long waves stood still while nobody was asked (contract… |
| [`InsightSummary.tsx`](panel/InsightSummary.tsx.md)               | The top of the Factory sidebar's Analytics tab: the answer's `summary` of the recent waves against those before. |
| [`InsightSwimlanes.tsx`](panel/InsightSwimlanes.tsx.md)           | Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role |
| [`PlanTree.tsx`](panel/PlanTree.tsx.md)                           | A plan card's tree (contract plan-tree-model): the plan row, its specification and minors branches, their tasks and… |
| [`UnloadedPlan.tsx`](panel/UnloadedPlan.tsx.md)                   | What a view shows of an ended plan it opens before the plan's waves, agents, points and feedback are loaded (contract… |
| [`WaveAnalytics.tsx`](panel/WaveAnalytics.tsx.md)                 | Analytics tab of the Factory sidebar: where the factory's money and time went, for all waves or a single one |
| [`agentWindow.ts`](panel/agentWindow.ts.md)                       | Opens an agent's floating window by its factory handle (`coder:&lt;taskId>`, `orchestrator:&lt;waveId>`, ...). |
| [`brainstormDocument.ts`](panel/brainstormDocument.ts.md)         | Builds the readable page of one brainstorm idea or plan: its tabs, headings and merged question and decision lists |
| [`brainstormOverview.ts`](panel/brainstormOverview.ts.md)         | The Brainstorm tab's flat model (contract brainstorm-overview): every idea and plan once, as a card in one of the… |
| [`decideInbox.ts`](panel/decideInbox.ts.md)                       | Collects everything waiting for the owner's decision into one ordered inbox for the Factory sidebar |
| [`factoryTab.ts`](panel/factoryTab.ts.md)                         | The factory panel's tab id, shared by the panel (./FactorySidebar) and its launcher (`features/pi/useThreadFactory`).… |
| [`fastLaneCards.ts`](panel/fastLaneCards.ts.md)                   | The Plans tab's cards of fast-lane tasks: tasks started outside a plan's wave (`tasks.start`), from the parsed… |
| [`mapAgentView.ts`](panel/mapAgentView.ts.md)                     | Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts |
| [`planTree.ts`](panel/planTree.ts.md)                             | A plan card's tree: the model between the brainstorm graph and the plan card's view (contract plan-tree-model). |
| [`sortedByValue.ts`](panel/sortedByValue.ts.md)                   | Sorts table rows by one value, ascending or descending, for the Factory sidebar's tables. |
| [`useBrainstorm.ts`](panel/useBrainstorm.ts.md)                   | Loads a factory session's brainstorm, keeps it current and sends the owner's additions, edits and deletions. |
| [`useFastLaneTasks.ts`](panel/useFastLaneTasks.ts.md)             | Gives the Plans tab a repository's fast-lane factory tasks and the time they were read. |
| [`useSessionWaves.ts`](panel/useSessionWaves.ts.md)               | Loads the factory work of one agent session: its waves as rows, active agents, cost and brainstorm reference. |
| [`waveAnalytics.ts`](panel/waveAnalytics.ts.md)                   | Defines the columns, cell texts and sorting of the table showing what each agent of a factory wave used and cost. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/passages/`](../../components/content/passages.md)
- [`src/frontend/components/diagram/`](../../components/diagram.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactorySetupDialog`](panel/setup/FactorySetupDialog.tsx.md#interface-FactorySetupDialog) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:20-28` |
| [`useAgentWindow`](panel/agentWindow.ts.md#interface-useAgentWindow) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/agentWindow.ts:12-14` |
| [`AgentLine`](panel/AgentLine.tsx.md#interface-AgentLine) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/AgentLine.tsx:19-31` |
| [`AgentWindowContext`](panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/factory/panel/agentWindow.ts:10` |
| [`FACTORY_TAB_ID`](panel/factoryTab.ts.md#interface-FACTORY_TAB_ID) | constant | ×1 | ×2 | The panel's pinned tab in the file panel. | `src/frontend/features/factory/panel/factoryTab.ts:5` |
| [`FactorySetupForm`](panel/setup/FactorySetupForm.tsx.md#interface-FactorySetupForm) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:28-37` |
| [`OpenAgentWindow`](panel/agentWindow.ts.md#interface-OpenAgentWindow) | type | ×1 | ×1 |  | `src/frontend/features/factory/panel/agentWindow.ts:8` |
| [`PlanDiscussion`](panel/BrainstormDocument.tsx.md#interface-PlanDiscussion) | interface | ×1 | ×1 | The chat beside the document: who gets its comments, and how a question about it is answered. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:39-43` |
| [`SessionFactory`](panel/useSessionWaves.ts.md#interface-SessionFactory) | interface | ×1 | ×5 | The factory's part of a session's panel. | `src/frontend/features/factory/panel/useSessionWaves.ts:19-32` |
| [`useSessionWaves`](panel/useSessionWaves.ts.md#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, as the factory selected and computed it. | `src/frontend/features/factory/panel/useSessionWaves.ts:107-123` |
| [`useSetupQuestion`](panel/setup/useSetupQuestion.ts.md#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` |

**`FactorySetupDialog`** · `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:20-28` · function · ×3 files · ×3 uses

```tsx
export function FactorySetupDialog({ repo, open, onClose, onSaved, dismiss }: FactorySetupDialogProps)
```

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:12-14` · function · ×3 files · ×3 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

**`AgentLine`** · `src/frontend/features/factory/panel/AgentLine.tsx:19-31` · function · ×1 files · ×1 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen }: AgentLineProps): ReactNode
```

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```

**`FACTORY_TAB_ID`** · `src/frontend/features/factory/panel/factoryTab.ts:5` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_TAB_ID
```

The panel's pinned tab in the file panel.

**`FactorySetupForm`** · `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:28-37` · function · ×1 files · ×1 uses

```tsx
export function FactorySetupForm({ repo, onSaved, dismiss }: FactorySetupFormProps)
```

**`OpenAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:8` · type · ×1 files · ×1 uses

```ts
export type OpenAgentWindow
```

**`PlanDiscussion`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:39-43` · interface · ×1 files · ×1 uses

```tsx
export interface PlanDiscussion
```

The chat beside the document: who gets its comments, and how a question about it is answered.

**`SessionFactory`** · `src/frontend/features/factory/panel/useSessionWaves.ts:19-32` · interface · ×1 files · ×5 uses

```ts
export interface SessionFactory
```

The factory's part of a session's panel.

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
