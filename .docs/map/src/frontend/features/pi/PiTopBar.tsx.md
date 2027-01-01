# `src/frontend/features/pi/PiTopBar.tsx`

Header controls of an agent thread: model and thinking pickers, context use, running factory agents, composer cost.

A thread's settings and readouts appear in the tab's top bar, or in a compact bar when the thread sits in a side panel. This file holds both forms, the rules for which models a session may pick, and the repository label at the composer that opens the repository's docs.

Consumes:
- The session's header: model, thinking levels, context use and active factory agents
- The user's model catalog and the app's model dropdown
- The thread's usage for cost and cached share
- The tab bar's slot elements, into which the tab's controls render as portals

Provides:
- The tab's top bar controls and the side panel's bar
- The translation between a session's models and the catalog's selectors
- The model picking logic as a hook, so a bar switching between a chat and an agent keeps one open dropdown
- The composer's cost readout and repository label

Invariants:
- Selecting a model the session does not offer does nothing

State:
- The models a user keeps per single-provider harness, in the per-user `harness_models` setting

Facts:
- The running-agents popover lists only the agents handed in as active: a finished factory agent is not in it
- The running-agent count shows also before the session reports any stats
- Active agents open as a list only with an agent window host; otherwise only the count shows
- A harness counts as single-provider when all its models name it as their provider
- The repository label is a button only when the repository has a docs folder

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/SessionDot.tsx`](../../components/ui/SessionDot.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/pi/ContextUsagePopover.tsx`](ContextUsagePopover.tsx.md)
- [`src/frontend/features/pi/ThreadAgents.tsx`](ThreadAgents.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/piModels.ts`](piModels.ts.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](repo-map/snapRepoMapView.tsx.md)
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
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/DocumentFrame.tsx`](../workbench/DocumentFrame.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiCatalogProps`](#interface-PiCatalogProps) | type | ×5 | ×8 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:47` |
| [`HarnessChoice`](../settings/ModelDropdown.tsx.md#interface-HarnessChoice) | re-export | ×2 | ×6 | from src/frontend/features/settings/ModelDropdown.tsx | `src/frontend/features/pi/PiTopBar.tsx:13` |
| [`PiModelControls`](#interface-PiModelControls) | interface | ×2 | ×3 | The session's model and thinking level as a header shows and changes them, with every model the harness offers. | `src/frontend/features/pi/PiTopBar.tsx:36-44` |
| [`PiPanelHeader`](#interface-PiPanelHeader) | interface | ×2 | ×2 |  | `src/frontend/features/pi/PiTopBar.tsx:49-58` |
| [`ThreadComposerUsage`](#interface-ThreadComposerUsage) | function | ×2 | ×2 | An agent thread's cost and cached share, with `subCost` (its factory agents') in brackets; a press lists its agents.… | `src/frontend/features/pi/PiTopBar.tsx:182-198` |
| [`PiPanelBar`](#interface-PiPanelBar) | function | ×1 | ×1 | The controls of a thread in a side panel, like a Pi tab's top bar, with a live dot and `actions`. | `src/frontend/features/pi/PiTopBar.tsx:253-268` |
| [`PiRepoLabel`](#interface-PiRepoLabel) | function | ×1 | ×1 | The folder a composer works in, after `mark` or a `tone` dot; its name opens the repository's map and docs. | `src/frontend/features/pi/PiTopBar.tsx:235-250` |
| [`PiThinkingSelector`](#interface-PiThinkingSelector) | function | ×1 | ×1 | The model's thinking levels as a labelled pill; nothing for a model without reasoning (`["off"]`). | `src/frontend/features/pi/PiTopBar.tsx:61-64` |
| [`PiTopBar`](#interface-PiTopBar) | function | ×1 | ×3 | A Pi tab's controls in the top bar: the running thread's (`header`), or before it runs `controls` and `harnessChoice`. | `src/frontend/features/pi/PiTopBar.tsx:208-227` |
| [`PiTopBarSlots`](#interface-PiTopBarSlots) | interface | ×1 | ×4 | The places of a tab's top bar that a Pi tab fills. | `src/frontend/features/pi/PiTopBar.tsx:201-205` |
| [`PiUsageStats`](#interface-PiUsageStats) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PiTopBar.tsx:30-33` |
| [`useHarnessModelPicking`](#interface-useHarnessModelPicking) | function | ×1 | ×1 | A hook, so a bar that swaps between a chat's and a harness's model keeps one dropdown open across the switch | `src/frontend/features/pi/PiTopBar.tsx:116-138` |
| [`PiModelDropdown`](#interface-PiModelDropdown) | function | ×0 | ×0 | The app's model dropdown for a harness session; nothing until the harness names its models. | `src/frontend/features/pi/PiTopBar.tsx:101-109` |
| [`PiUsage`](#interface-PiUsage) | function | ×0 | ×0 | `62.8k (6%)`: the context use, which opens its breakdown with `context`; nothing while it is unknown. | `src/frontend/features/pi/PiTopBar.tsx:159-179` |

<a id="interface-PiCatalogProps"></a>

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:47` · type · ×5 files · ×8 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

<a id="interface-HarnessChoice"></a>

**`HarnessChoice`** · `src/frontend/features/pi/PiTopBar.tsx:13` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/features/settings/ModelDropdown.tsx`](../settings/ModelDropdown.tsx.md#interface-HarnessChoice)

<a id="interface-PiModelControls"></a>

**`PiModelControls`** · `src/frontend/features/pi/PiTopBar.tsx:36-44` · interface · ×2 files · ×3 uses

```tsx
export interface PiModelControls
```

The session's model and thinking level as a header shows and changes them, with every model the harness offers.

<a id="interface-PiPanelHeader"></a>

**`PiPanelHeader`** · `src/frontend/features/pi/PiTopBar.tsx:49-58` · interface · ×2 files · ×2 uses

```tsx
export interface PiPanelHeader
```

<a id="interface-ThreadComposerUsage"></a>

**`ThreadComposerUsage`** · `src/frontend/features/pi/PiTopBar.tsx:182-198` · function · ×2 files · ×2 uses

```tsx
export function ThreadComposerUsage({ threadId, subCost = null, factory }: { threadId: string; subCost?: number | null; factory?: FactoryAgents })
```

An agent thread's cost and cached share, with `subCost` (its factory agents') in brackets; a press lists its agents. Nothing until it used something.

<a id="interface-PiPanelBar"></a>

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:253-268` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The controls of a thread in a side panel, like a Pi tab's top bar, with a live dot and `actions`.

<a id="interface-PiRepoLabel"></a>

**`PiRepoLabel`** · `src/frontend/features/pi/PiTopBar.tsx:235-250` · function · ×1 files · ×1 uses

```tsx
export function PiRepoLabel({ repo, tone, mark }: { repo: string; tone?: StatusTone; mark?: ReactNode })
```

The folder a composer works in, after `mark` or a `tone` dot; its name opens the repository's map and docs.

<a id="interface-PiThinkingSelector"></a>

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:61-64` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The model's thinking levels as a labelled pill; nothing for a model without reasoning (`["off"]`).

<a id="interface-PiTopBar"></a>

**`PiTopBar`** · `src/frontend/features/pi/PiTopBar.tsx:208-227` · function · ×1 files · ×3 uses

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

**`PiTopBarSlots`** · `src/frontend/features/pi/PiTopBar.tsx:201-205` · interface · ×1 files · ×4 uses

```tsx
export interface PiTopBarSlots
```

The places of a tab's top bar that a Pi tab fills.

<a id="interface-PiUsageStats"></a>

**`PiUsageStats`** · `src/frontend/features/pi/PiTopBar.tsx:30-33` · interface · ×1 files · ×1 uses

```tsx
export interface PiUsageStats
```

<a id="interface-useHarnessModelPicking"></a>

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:116-138` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

A hook, so a bar that swaps between a chat's and a harness's model keeps one dropdown open across the switch

<a id="interface-PiModelDropdown"></a>

**`PiModelDropdown`** · `src/frontend/features/pi/PiTopBar.tsx:101-109` · function · ×0 files · ×0 uses

```tsx
export function PiModelDropdown({ controls, modelProps, harnessChoice }: {
  controls: PiModelControls
  modelProps: PiCatalogProps
  harnessChoice?: HarnessChoice
})
```

The app's model dropdown for a harness session; nothing until the harness names its models.

<a id="interface-PiUsage"></a>

**`PiUsage`** · `src/frontend/features/pi/PiTopBar.tsx:159-179` · function · ×0 files · ×0 uses

```tsx
export function PiUsage({ stats, context, harnessSessionId }: {
  stats: PiUsageStats | null
  context?: ContextBreakdown | null
  harnessSessionId?: string | null
})
```

`62.8k (6%)`: the context use, which opens its breakdown with `context`; nothing while it is unknown.
