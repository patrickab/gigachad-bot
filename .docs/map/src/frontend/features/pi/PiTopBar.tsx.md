# `src/frontend/features/pi/PiTopBar.tsx`

Header controls of an agent thread: harness, model and thinking pickers, context use, cost and running agents

A thread's settings and readouts appear in the tab's top bar, or in a compact bar when the thread sits in a side panel. This file holds both forms, the rules for which models a session may pick, and the repository label at the composer that opens the repository's docs.

Consumes:
- The session's or thread's header: model, thinking levels, context use and active factory agents
- The user's model catalog and the app's model dropdown
- The thread's usage for cost and cached share
- The tab bar's slot elements, into which the tab's controls render as portals

Provides:
- The tab's top bar controls and the side panel's bar
- The translation between a session's models and the catalog's selectors
- The model picking logic as a hook, so a bar switching between a chat and an agent keeps one open dropdown
- The composer's cost readout and repository label

Invariants:
- A model that a session reaches through the app's own gateway has the same catalog name as the direct one, and the session's own provider wins when both exist
- Selecting a model the session does not offer does nothing
- Nothing is shown for figures not yet reported, except context use reported without a token count or share, which shows as `?`

State:
- The models a user keeps per single-provider harness, in the per-user `harness_models` setting

Facts:
- A harness counts as single-provider when all its models name it as their provider; it then gets one tab and its own Manage models
- With nothing kept yet, a single-provider harness offers all its models; once the user has dropped every one, its list is empty
- The model dropdown stays available without models while a harness choice exists, so a person can still switch away
- The running-agent count is the number of agent rows passed in, and shows also before the session reports any stats
- Cost in brackets is that of the factory agents: left out below half a cent or when null, and absent in docked threads
- Active agents open as a list only with an agent window host; otherwise only the count shows
- The repository label is a button only when the repository has a docs folder

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/features/factory/panel/AgentLine.tsx`](../factory/panel/AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../factory/panel/agentWindow.ts.md)
- [`src/frontend/features/pi/ContextUsagePopover.tsx`](ContextUsagePopover.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](RepoWiki.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/piModels.ts`](piModels.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../settings/ReasoningSelector.tsx.md)
- [`src/frontend/features/threads/threadUsage.ts`](../threads/threadUsage.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](session-page/SessionLog.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiCatalogProps`](#interface-PiCatalogProps) | type | ×4 | ×7 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:46` |
| [`HarnessChoice`](../settings/ModelDropdown.tsx.md#interface-HarnessChoice) | re-export | ×2 | ×6 | from src/frontend/features/settings/ModelDropdown.tsx | `src/frontend/features/pi/PiTopBar.tsx:11` |
| [`PiModelControls`](#interface-PiModelControls) | interface | ×2 | ×3 | The session's model and thinking level as a header shows and changes them, with every model the harness offers. | `src/frontend/features/pi/PiTopBar.tsx:35-43` |
| [`PiPanelBar`](#interface-PiPanelBar) | function | ×1 | ×1 | The controls of a thread in a side panel, like a Pi tab's top bar, with a live dot and `actions`. | `src/frontend/features/pi/PiTopBar.tsx:286-300` |
| [`PiPanelHeader`](#interface-PiPanelHeader) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PiTopBar.tsx:48-54` |
| [`PiRepoLabel`](#interface-PiRepoLabel) | function | ×1 | ×1 | The folder a composer works in, after `mark` or a `tone` dot; its name opens the wiki of a `.docs` folder. | `src/frontend/features/pi/PiTopBar.tsx:267-283` |
| [`PiThinkingSelector`](#interface-PiThinkingSelector) | function | ×1 | ×1 | The model's thinking levels as a labelled pill; nothing for a model without reasoning (`["off"]`). | `src/frontend/features/pi/PiTopBar.tsx:57-60` |
| [`PiTopBar`](#interface-PiTopBar) | function | ×1 | ×3 | A Pi tab's controls in the top bar: the running thread's (`header`), or before it runs `controls` and `harnessChoice`. | `src/frontend/features/pi/PiTopBar.tsx:248-264` |
| [`PiTopBarSlots`](#interface-PiTopBarSlots) | interface | ×1 | ×4 | The places of a tab's top bar that a Pi tab fills. | `src/frontend/features/pi/PiTopBar.tsx:241-245` |
| [`PiUsageStats`](#interface-PiUsageStats) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PiTopBar.tsx:29-32` |
| [`ThreadComposerUsage`](#interface-ThreadComposerUsage) | function | ×1 | ×1 | An agent thread's cost and cached share, with `subCost` (its factory agents') in brackets; nothing until its usage is… | `src/frontend/features/pi/PiTopBar.tsx:225-238` |
| [`formatSessionCost`](#interface-formatSessionCost) | function | ×1 | ×1 | `0.16$ (0.40$)`: the main agent's cost, then its factory tasks' unless they round to nothing; `(?)` when unknown. | `src/frontend/features/pi/PiTopBar.tsx:143-146` |
| [`useHarnessModelPicking`](#interface-useHarnessModelPicking) | function | ×1 | ×1 | A hook, so a bar that swaps between a chat's and a harness's model keeps one dropdown open across the switch | `src/frontend/features/pi/PiTopBar.tsx:112-134` |
| [`PiModelDropdown`](#interface-PiModelDropdown) | function | ×0 | ×0 | The app's model dropdown for a harness session; nothing until the harness names its models. | `src/frontend/features/pi/PiTopBar.tsx:97-105` |
| [`PiUsage`](#interface-PiUsage) | function | ×0 | ×0 | `⟳2 · 62.8k (6%)`: the running factory agents and the context use; nothing while there is neither. The context opens… | `src/frontend/features/pi/PiTopBar.tsx:191-222` |

<a id="interface-PiCatalogProps"></a>

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:46` · type · ×4 files · ×7 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

<a id="interface-HarnessChoice"></a>

**`HarnessChoice`** · `src/frontend/features/pi/PiTopBar.tsx:11` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/features/settings/ModelDropdown.tsx`](../settings/ModelDropdown.tsx.md#interface-HarnessChoice)

<a id="interface-PiModelControls"></a>

**`PiModelControls`** · `src/frontend/features/pi/PiTopBar.tsx:35-43` · interface · ×2 files · ×3 uses

```tsx
export interface PiModelControls
```

The session's model and thinking level as a header shows and changes them, with every model the harness offers.

<a id="interface-PiPanelBar"></a>

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:286-300` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The controls of a thread in a side panel, like a Pi tab's top bar, with a live dot and `actions`.

<a id="interface-PiPanelHeader"></a>

**`PiPanelHeader`** · `src/frontend/features/pi/PiTopBar.tsx:48-54` · interface · ×1 files · ×1 uses

```tsx
export interface PiPanelHeader
```

<a id="interface-PiRepoLabel"></a>

**`PiRepoLabel`** · `src/frontend/features/pi/PiTopBar.tsx:267-283` · function · ×1 files · ×1 uses

```tsx
export function PiRepoLabel({ repo, tone, mark }: { repo: string; tone?: StatusTone; mark?: ReactNode })
```

The folder a composer works in, after `mark` or a `tone` dot; its name opens the wiki of a `.docs` folder.

<a id="interface-PiThinkingSelector"></a>

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:57-60` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The model's thinking levels as a labelled pill; nothing for a model without reasoning (`["off"]`).

<a id="interface-PiTopBar"></a>

**`PiTopBar`** · `src/frontend/features/pi/PiTopBar.tsx:248-264` · function · ×1 files · ×3 uses

```tsx
export function PiTopBar({ slots, header, controls, harnessChoice, modelProps }: {
  slots: PiTopBarSlots
  header: PiPanelHeader | null
  controls?: PiModelControls
  harnessChoice?: HarnessChoice
  modelProps: PiCatalogProps
})
```

A Pi tab's controls in the top bar: the running thread's (`header`), or before it runs `controls` and `harnessChoice`.

<a id="interface-PiTopBarSlots"></a>

**`PiTopBarSlots`** · `src/frontend/features/pi/PiTopBar.tsx:241-245` · interface · ×1 files · ×4 uses

```tsx
export interface PiTopBarSlots
```

The places of a tab's top bar that a Pi tab fills.

<a id="interface-PiUsageStats"></a>

**`PiUsageStats`** · `src/frontend/features/pi/PiTopBar.tsx:29-32` · interface · ×1 files · ×1 uses

```tsx
export interface PiUsageStats
```

<a id="interface-ThreadComposerUsage"></a>

**`ThreadComposerUsage`** · `src/frontend/features/pi/PiTopBar.tsx:225-238` · function · ×1 files · ×1 uses

```tsx
export function ThreadComposerUsage({ threadId, subCost = null }: { threadId: string; subCost?: number | null })
```

An agent thread's cost and cached share, with `subCost` (its factory agents') in brackets; nothing until its usage is read.

<a id="interface-formatSessionCost"></a>

**`formatSessionCost`** · `src/frontend/features/pi/PiTopBar.tsx:143-146` · function · ×1 files · ×1 uses

```tsx
export function formatSessionCost(cost: number, subCost: number | null): string
```

`0.16$ (0.40$)`: the main agent's cost, then its factory tasks' unless they round to nothing; `(?)` when unknown.

<a id="interface-useHarnessModelPicking"></a>

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:112-134` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

A hook, so a bar that swaps between a chat's and a harness's model keeps one dropdown open across the switch

<a id="interface-PiModelDropdown"></a>

**`PiModelDropdown`** · `src/frontend/features/pi/PiTopBar.tsx:97-105` · function · ×0 files · ×0 uses

```tsx
export function PiModelDropdown({ controls, modelProps, harnessChoice }: {
  controls: PiModelControls
  modelProps: PiCatalogProps
  harnessChoice?: HarnessChoice
})
```

The app's model dropdown for a harness session; nothing until the harness names its models.

<a id="interface-PiUsage"></a>

**`PiUsage`** · `src/frontend/features/pi/PiTopBar.tsx:191-222` · function · ×0 files · ×0 uses

```tsx
export function PiUsage({ stats, context, harnessSessionId, activeAgents }: {
  stats: PiUsageStats | null
  context?: ContextBreakdown | null
  harnessSessionId?: string | null
  activeAgents?: readonly FactoryAgentRow[]
})
```

`⟳2 · 62.8k (6%)`: the running factory agents and the context use; nothing while there is neither.
The context opens its breakdown with `context`, the agent count its rows inside an agent window host.
