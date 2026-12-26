# `src/frontend/features/factory-panel`

The panel beside an agent session that shows and steers its agent factory work: plans, analytics and docs.

The agent factory runs coding agents in the background; through this panel the owner follows that work and decides what waits on them while talking to the supervising agent. The coding-agent tab in `src/frontend/features/pi` opens it for its thread, and the factory's agents open in floating windows, which the app shell provides through `agentWindow.ts`.

`FactorySidebar.tsx` is the panel: it reads the brainstorm (the factory's planning record), shows its plans as cards, or as the graph in `planGraph/`, and switches to Analytics and Docs. Pure model files turn the factory's answers into the cards and the per-agent wave table, while the other Analytics charts and tables are mapped in their view files; plans, tasks and waves keep their last good answer when a read fails. The factory keeps the records, read through the backend; view choices and a small cache of factory answers stay in the browser.

## Boundaries

- Imports neither `src/frontend/features/pi` nor `src/frontend/features/factory`; of the features it uses only the editor's file panel
- A factory figure that is unknown (null) must read as unknown or be left out, never as 0

## Where to change

- Change which status section an idea or plan falls into, or what counts as waiting for the owner: `src/frontend/features/factory-panel/brainstormOverview.ts`, `src/frontend/features/factory-panel/decideInbox.ts`
- Add a section to the full page of an idea or plan (needs a heading in the model and content in the view): `src/frontend/features/factory-panel/BrainstormDocument.tsx`, `src/frontend/features/factory-panel/brainstormDocument.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                      | Description |
| ------------------------------------------------------------------------- | --- |
| [`planGraph/`](factory-panel/planGraph.md)                                | The graph of the agent factory's plans, waves and tasks: what it shows, how it connects, the selected card's details. |
| [`AgentLine.tsx`](factory-panel/AgentLine.tsx.md)                         | One-line agent row: role, name, then tier, tokens in/out and cost; the whole row opens the agent window. |
| [`BrainstormCards.tsx`](factory-panel/BrainstormCards.tsx.md)             | The Brainstorm tab's flat cards (contract brainstorm-overview) and the record pieces its documents… |
| [`BrainstormDocument.tsx`](factory-panel/BrainstormDocument.tsx.md)       | One idea's or plan's document in the Brainstorm panel (contract brainstorm-document): a written page in place of the… |
| [`DecideInbox.tsx`](factory-panel/DecideInbox.tsx.md)                     | The Factory sidebar's Decide inbox: one collapsed row per item that waits on the owner (model ./decideInbox), expanding… |
| [`DecidedForYou.tsx`](factory-panel/DecidedForYou.tsx.md)                 | The factory sidebar's "Decided for you" list: decisions taken on the owner's behalf (contract decision-asks-api, `GET… |
| [`FactoryDocs.tsx`](factory-panel/FactoryDocs.tsx.md)                     | The Factory sidebar's Docs tab (./FactorySidebar.tsx): what an agent of the chosen role loads of the session repo's map… |
| [`FactoryRelease.tsx`](factory-panel/FactoryRelease.tsx.md)               | The Factory sidebar's release indicator: whether the running factory is behind its repository's master, and promoting… |
| [`FactorySidebar.tsx`](factory-panel/FactorySidebar.tsx.md)               | The factory panel of a factory session (a Pi session or an agent thread, `features/pi/useThreadFactory`), the first… |
| [`InsightBlockers.tsx`](factory-panel/InsightBlockers.tsx.md)             | What blocks the factory, for the Analytics tab: failed calls, waiting share per role and the error log (contract… |
| [`InsightCharts.tsx`](factory-panel/InsightCharts.tsx.md)                 | Graphical charts for the Factory sidebar's Analytics tab: horizontal bars, bars switchable to box plots, stacked bars… |
| [`InsightContext.tsx`](factory-panel/InsightContext.tsx.md)               | The Analytics tab's context views (contract insights-metrics-ui): whether a role's context can be cache-optimised. |
| [`InsightRuntime.tsx`](factory-panel/InsightRuntime.tsx.md)               | The Analytics tab's runtime views (contract insights-metrics-ui): where a scope's wall time went, and how parallel it… |
| [`InsightSpecifications.tsx`](factory-panel/InsightSpecifications.tsx.md) | The Analytics tab's specifications table (contract insights-metrics-ui): each specification's inputs beside its outcome. |
| [`InsightSummary.tsx`](factory-panel/InsightSummary.tsx.md)               | The top of the Factory sidebar's Analytics tab: the answer's `summary` of the recent waves against those before. |
| [`InsightSwimlanes.tsx`](factory-panel/InsightSwimlanes.tsx.md)           | Swimlanes of one wave's agents on a shared time axis, grouped by role, for the Analytics tab's "Where the time went". |
| [`PlanTree.tsx`](factory-panel/PlanTree.tsx.md)                           | A plan card's tree (contract plan-tree-model): the plan row, its specification and minors branches, their tasks and… |
| [`WaveAnalytics.tsx`](factory-panel/WaveAnalytics.tsx.md)                 | The Factory sidebar's Analytics tab: the factory's `insights` answer for all waves or one. |
| [`agentWindow.ts`](factory-panel/agentWindow.ts.md)                       | Opens an agent's floating window by its factory handle (`coder:&lt;taskId>`, `orchestrator:&lt;waveId>`, ...). |
| [`brainstormDocument.ts`](factory-panel/brainstormDocument.ts.md)         | The Brainstorm panel's documents (contract brainstorm-document): one idea's or plan's page, derived from the sections… |
| [`brainstormOverview.ts`](factory-panel/brainstormOverview.ts.md)         | The Brainstorm tab's flat model (contract brainstorm-overview): every idea and plan once, as a card in one of the… |
| [`decideInbox.ts`](factory-panel/decideInbox.ts.md)                       | The Factory sidebar's Decide inbox model: every item that needs the owner, each once. Pure, no React; DecideInbox.tsx… |
| [`factoryTab.ts`](factory-panel/factoryTab.ts.md)                         | The factory panel's tab id, shared by the panel (./FactorySidebar) and its launcher (`features/pi/useThreadFactory`).… |
| [`fastLaneCards.ts`](factory-panel/fastLaneCards.ts.md)                   | The Plans tab's cards of fast-lane tasks: tasks started outside a plan's wave (`tasks.start`), from the parsed… |
| [`mapAgentView.ts`](factory-panel/mapAgentView.ts.md)                     | What an agent loads of a repository's map (`map.agentView`), read for the Factory sidebar's Docs tab… |
| [`planTree.ts`](factory-panel/planTree.ts.md)                             | A plan card's tree: the model between the brainstorm graph and the plan card's view (contract plan-tree-model). |
| [`sortedByValue.ts`](factory-panel/sortedByValue.ts.md)                   | Stable sort of table rows by one sortable value; shared by the Factory sidebar's tables. |
| [`useBrainstorm.ts`](factory-panel/useBrainstorm.ts.md)                   | The brainstorm of a factory session and the owner's edits: add (e.g. the answer field's decision), edit and purge.… |
| [`useFastLaneTasks.ts`](factory-panel/useFastLaneTasks.ts.md)             | The fast-lane cards of a repo for the Plans tab: the shared `tasks.list` with the time it was read, provides… |
| [`useSessionWaves.ts`](factory-panel/useSessionWaves.ts.md)               | What a factory session's top bar, panel and phone view show (a Pi session or an agent thread, by its id as the… |
| [`waveAnalytics.ts`](factory-panel/waveAnalytics.ts.md)                   | Wave analytics table model (no React): the columns of a `waves.table` answer, their cell texts and the row sort. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/diagram/`](../components/diagram.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../lib/factory-answers.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAgentWindow`](factory-panel/agentWindow.ts.md#interface-useAgentWindow) | function | ×3 | ×3 |  | `src/frontend/features/factory-panel/agentWindow.ts:12-14` |
| [`AgentLine`](factory-panel/AgentLine.tsx.md#interface-AgentLine) | function | ×1 | ×1 |  | `src/frontend/features/factory-panel/AgentLine.tsx:19-31` |
| [`AgentWindowContext`](factory-panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/factory-panel/agentWindow.ts:10` |
| [`FACTORY_TAB_ID`](factory-panel/factoryTab.ts.md#interface-FACTORY_TAB_ID) | constant | ×1 | ×1 | The panel's pinned tab in the file panel. | `src/frontend/features/factory-panel/factoryTab.ts:5` |
| [`OpenAgentWindow`](factory-panel/agentWindow.ts.md#interface-OpenAgentWindow) | type | ×1 | ×1 |  | `src/frontend/features/factory-panel/agentWindow.ts:8` |
| [`SessionFactory`](factory-panel/useSessionWaves.ts.md#interface-SessionFactory) | interface | ×1 | ×5 | The factory's part of a session's panel. | `src/frontend/features/factory-panel/useSessionWaves.ts:19-32` |
| [`useSessionWaves`](factory-panel/useSessionWaves.ts.md#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, as the factory selected and computed it. | `src/frontend/features/factory-panel/useSessionWaves.ts:107-123` |

**`useAgentWindow`** · `src/frontend/features/factory-panel/agentWindow.ts:12-14` · function · ×3 files · ×3 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

**`AgentLine`** · `src/frontend/features/factory-panel/AgentLine.tsx:19-31` · function · ×1 files · ×1 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen }: AgentLineProps): ReactNode
```

**`AgentWindowContext`** · `src/frontend/features/factory-panel/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```

**`FACTORY_TAB_ID`** · `src/frontend/features/factory-panel/factoryTab.ts:5` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TAB_ID
```

The panel's pinned tab in the file panel.

**`OpenAgentWindow`** · `src/frontend/features/factory-panel/agentWindow.ts:8` · type · ×1 files · ×1 uses

```ts
export type OpenAgentWindow
```

**`SessionFactory`** · `src/frontend/features/factory-panel/useSessionWaves.ts:19-32` · interface · ×1 files · ×5 uses

```ts
export interface SessionFactory
```

The factory's part of a session's panel.

**`useSessionWaves`** · `src/frontend/features/factory-panel/useSessionWaves.ts:107-123` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`, as the factory selected and computed it.

- A null `sessionId` reads nothing (`isRead` false), e.g. a thread without an original Pi session
- Kept current while the app tab is in front and the page is visible, also with the panel closed: the top bar shows it too
- Until the first read answers, the answer this browser last stored for the session (`localStorage`)
- A failed read, or one the parser rejects, keeps the last answer and is reported in `error`
