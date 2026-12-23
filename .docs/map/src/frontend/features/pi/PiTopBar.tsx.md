# `src/frontend/features/pi/PiTopBar.tsx`

The Pi tab's top bar pills and composer readouts for model, thinking, context, cost and cache share, plus the panel bar.

Readouts are PiUsage (context use and active agents in the top bar) and ThreadComposerUsage (a thread's cost and cached share from useThreadUsage, before the composer's dictation button); PiPanelBar is the same controls in a side panel's header.

Consumes:
- useThreadUsage from features/threads/threadUsage
- ModelDropdown, ReasoningSelector, PillPopover
- FactoryAgentRow, formatKnown from lib/domain/factory
- ContextUsagePopover for the context breakdown

Provides:
- PiTopBar, PiPanelBar, PiTopBarPlaceContext and its hooks
- PiModelDropdown, PiThinkingSelector, useHarnessModelPicking
- ThreadComposerUsage, PiUsage, formatSessionCost
- PiUsageStats, PiPanelHeader, PiTopBarHeader, PiModelControls types

Invariants:
- ThreadComposerUsage shows the sub-cost in brackets only when subCost is a number; null or absent shows the thread's own cost alone

Facts:
- formatSessionCost still accepts a null subCost (unknown mark), but no caller passes null
- PiPanelHeader.sessionName is set only by tests; production never reads it

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/PopoverSelector.tsx`](../../components/ui/PopoverSelector.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/TopBarFit.tsx`](../../components/ui/TopBarFit.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../chat/ContextUsage.tsx.md)
- [`src/frontend/features/pi/AgentLine.tsx`](AgentLine.tsx.md)
- [`src/frontend/features/pi/ContextUsagePopover.tsx`](ContextUsagePopover.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](RepoWiki.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../settings/ReasoningSelector.tsx.md)
- [`src/frontend/features/threads/threadUsage.ts`](../threads/threadUsage.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](useThreadWorkspace.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiCatalogProps`](#interface-PiCatalogProps) | type | ×4 | ×6 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:76` |
| [`HarnessChoice`](../settings/ModelDropdown.tsx.md#interface-HarnessChoice) | re-export | ×2 | ×6 | from src/frontend/features/settings/ModelDropdown.tsx | `src/frontend/features/pi/PiTopBar.tsx:25` |
| [`PiModelControls`](#interface-PiModelControls) | interface | ×2 | ×3 | The session's model and thinking level as a header shows and changes them, with every model Pi offers it… | `src/frontend/features/pi/PiTopBar.tsx:58-66` |
| [`PiTopBarHeader`](#interface-PiTopBarHeader) | type | ×2 | ×2 | What a Pi tab's top bar shows of a running session or thread: a panel's header plus the turn column and the Factory… | `src/frontend/features/pi/PiTopBar.tsx:443-448` |
| [`PiPanelBar`](#interface-PiPanelBar) | function | ×1 | ×1 | The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar:… | `src/frontend/features/pi/PiTopBar.tsx:453-466` |
| [`PiRepoLabel`](#interface-PiRepoLabel) | function | ×1 | ×2 | The mount a composer runs in, after its state: a `tone` dot, or `mark` (e.g. the session's live dot) when given. | `src/frontend/features/pi/PiTopBar.tsx:413-429` |
| [`PiThinkingSelector`](#interface-PiThinkingSelector) | function | ×1 | ×1 | The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model… | `src/frontend/features/pi/PiTopBar.tsx:106-109` |
| [`PiTopBar`](#interface-PiTopBar) | function | ×1 | ×3 | A Pi tab's controls in the tab's top bar, one pill per control: harness, thinking, model, then the context readout at… | `src/frontend/features/pi/PiTopBar.tsx:388-405` |
| [`PiTopBarPlaceContext`](#interface-PiTopBarPlaceContext) | constant | ×1 | ×2 | The place of a Pi tab's bar for a thread's workspace controls; outside a bar nothing is shown. | `src/frontend/features/pi/PiTopBar.tsx:355` |
| [`PiTopBarSlots`](#interface-PiTopBarSlots) | interface | ×1 | ×4 | The tab top bar's places a Pi tab fills: one pill each for the harness, the thinking level and the model, then where a… | `src/frontend/features/pi/PiTopBar.tsx:343-349` |
| [`PiUsageStats`](#interface-PiUsageStats) | type | ×1 | ×1 | What the top bar's readout reads of a session's stats: an agent thread has its context use only. | `src/frontend/features/pi/PiTopBar.tsx:432` |
| [`ThreadComposerUsage`](#interface-ThreadComposerUsage) | function | ×1 | ×1 | An agent thread's cost and cached share before the composer's dictation button; nothing until its usage is read.… | `src/frontend/features/pi/PiTopBar.tsx:324-337` |
| [`piModelFor`](#interface-piModelFor) | function | ×1 | ×1 | The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session… | `src/frontend/features/pi/PiTopBar.tsx:87-91` |
| [`useHarnessModelPicking`](#interface-useHarnessModelPicking) | function | ×1 | ×1 | What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a… | `src/frontend/features/pi/PiTopBar.tsx:182-205` |
| [`usePiTopBarPlace`](#interface-usePiTopBarPlace) | function | ×1 | ×1 | The content placed in a bar and the place to provide as `PiTopBarPlaceContext`; a cleanup clears only its own content. | `src/frontend/features/pi/PiTopBar.tsx:358-365` |
| [`usePlaceInPiTopBar`](#interface-usePlaceInPiTopBar) | function | ×1 | ×1 | Hands `content` to the bar's place while the caller is mounted; `content` is memoized by the caller, a new node… | `src/frontend/features/pi/PiTopBar.tsx:368-371` |
| [`PiComposerUsage`](#interface-PiComposerUsage) | function | ×0 | ×0 | The session's cached share and cost before the composer's dictation button, `0.16$ (0.40$) · 75% cached`. | `src/frontend/features/pi/PiTopBar.tsx:308-318` |
| [`PiModelDropdown`](#interface-PiModelDropdown) | function | ×0 | ×0 | The session's model: the app's dropdown over the user's catalog (`modelProps`), as a chat's. | `src/frontend/features/pi/PiTopBar.tsx:164-174` |
| [`PiPanelHeader`](#interface-PiPanelHeader) | interface | ×0 | ×0 | What a side panel's bar shows: a Pi session's header or an agent thread's, which adds its harness choice. | `src/frontend/features/pi/PiTopBar.tsx:94-100` |
| [`PiSessionControls`](#interface-PiSessionControls) | interface | ×0 | ×0 | The session's model, thinking and usage. | `src/frontend/features/pi/PiTopBar.tsx:69-73` |
| [`PiSessionStats`](#interface-PiSessionStats) | interface | ×0 | ×0 | The session's cost and the current context window use the top bar reads (F3). | `src/frontend/features/pi/PiTopBar.tsx:45-55` |
| [`PiTopBarPlace`](#interface-PiTopBarPlace) | type | ×0 | ×0 | Shows `content` in the bar's place until the returned cleanup clears it, unless other content took over meanwhile. | `src/frontend/features/pi/PiTopBar.tsx:352` |
| [`PiUsage`](#interface-PiUsage) | function | ×0 | ×0 | The top bar's readout as one line, `⟳2 · 62.8k (6%)`: running factory agents (only while some run), context tokens and… | `src/frontend/features/pi/PiTopBar.tsx:273-305` |
| [`cacheHitRate`](#interface-cacheHitRate) | function | ×0 | ×0 | Share of the session's prompt tokens read from cache, null before any. | `src/frontend/features/pi/PiTopBar.tsx:221-225` |
| [`formatSessionCost`](#interface-formatSessionCost) | function | ×0 | ×0 | `521$ (486$)` or `0.16$ (0.40$)`: the main agent's cost, then its subagents' and factory tasks' in brackets, left out… | `src/frontend/features/pi/PiTopBar.tsx:215-218` |
| [`piGatewayId`](#interface-piGatewayId) | function | ×0 | ×0 | The gateway's `&lt;provider>/&lt;id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's… | `src/frontend/features/pi/PiTopBar.tsx:82-84` |

<a id="interface-PiCatalogProps"></a>

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:76` · type · ×4 files · ×6 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

<a id="interface-HarnessChoice"></a>

**`HarnessChoice`** · `src/frontend/features/pi/PiTopBar.tsx:25` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/features/settings/ModelDropdown.tsx`](../settings/ModelDropdown.tsx.md#interface-HarnessChoice)

<a id="interface-PiModelControls"></a>

**`PiModelControls`** · `src/frontend/features/pi/PiTopBar.tsx:58-66` · interface · ×2 files · ×3 uses

```tsx
export interface PiModelControls
```

The session's model and thinking level as a header shows and changes them, with every model Pi offers it (`get_available_models`).

<a id="interface-PiTopBarHeader"></a>

**`PiTopBarHeader`** · `src/frontend/features/pi/PiTopBar.tsx:443-448` · type · ×2 files · ×2 uses

```tsx
export type PiTopBarHeader
```

What a Pi tab's top bar shows of a running session or thread: a panel's header plus the turn column and the Factory button.

<a id="interface-PiPanelBar"></a>

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:453-466` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar: live dot, harness
(a thread's, when it has a choice), thinking, model, then the context readout and `actions`.

<a id="interface-PiRepoLabel"></a>

**`PiRepoLabel`** · `src/frontend/features/pi/PiTopBar.tsx:413-429` · function · ×1 files · ×2 uses

```tsx
export function PiRepoLabel({ repo, tone, mark }: { repo: string; tone?: StatusTone; mark?: ReactNode })
```

The mount a composer runs in, after its state: a `tone` dot, or `mark` (e.g. the session's live dot) when given.

- A repo with a `.docs` folder makes its name a button that opens the docs' wiki view (./RepoWiki) in the file panel

<a id="interface-PiThinkingSelector"></a>

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:106-109` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model pills beside it.
Nothing for a model without reasoning (`["off"]`).

<a id="interface-PiTopBar"></a>

**`PiTopBar`** · `src/frontend/features/pi/PiTopBar.tsx:388-405` · function · ×1 files · ×3 uses

```tsx
export function PiTopBar({ slots, header, controls, harnessChoice, modelProps }: {
  slots: PiTopBarSlots
  header: PiTopBarHeader | null
  controls?: PiModelControls
  harnessChoice?: HarnessChoice
  modelProps: PiCatalogProps
})
```

A Pi tab's controls in the tab's top bar, one pill per control: harness, thinking, model, then the context readout at the right.

They show the running session's or thread's (`header`), or before it runs `controls` and `harnessChoice`, what a new one starts on.

<a id="interface-PiTopBarPlaceContext"></a>

**`PiTopBarPlaceContext`** · `src/frontend/features/pi/PiTopBar.tsx:355` · constant · ×1 files · ×2 uses

```tsx
export const PiTopBarPlaceContext
```

The place of a Pi tab's bar for a thread's workspace controls; outside a bar nothing is shown.

<a id="interface-PiTopBarSlots"></a>

**`PiTopBarSlots`** · `src/frontend/features/pi/PiTopBar.tsx:343-349` · interface · ×1 files · ×4 uses

```tsx
export interface PiTopBarSlots
```

The tab top bar's places a Pi tab fills: one pill each for the harness, the thinking level and the model, then where a chat's bar has
its reasoning selector, model dropdown and context readout.

<a id="interface-PiUsageStats"></a>

**`PiUsageStats`** · `src/frontend/features/pi/PiTopBar.tsx:432` · type · ×1 files · ×1 uses

```tsx
export type PiUsageStats
```

What the top bar's readout reads of a session's stats: an agent thread has its context use only.

<a id="interface-ThreadComposerUsage"></a>

**`ThreadComposerUsage`** · `src/frontend/features/pi/PiTopBar.tsx:324-337` · function · ×1 files · ×1 uses

```tsx
export function ThreadComposerUsage({ threadId, subCost = null }: { threadId: string; subCost?: number | null })
```

An agent thread's cost and cached share before the composer's dictation button; nothing until its usage is read.
`subCost` (its subagents' and factory agents') shows in brackets, none while it is null or absent.

<a id="interface-piModelFor"></a>

**`piModelFor`** · `src/frontend/features/pi/PiTopBar.tsx:87-91` · function · ×1 files · ×1 uses

```tsx
export function piModelFor(models: PiModel[], selector: string): PiModel | null
```

The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session offers none.

<a id="interface-useHarnessModelPicking"></a>

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:182-205` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a proprietary
harness, its own Manage models. Null without controls, and without models unless the harness can still be switched away.

A hook, not a component, so a bar that swaps between a chat's model and a harness's keeps one dropdown, open across the switch.

<a id="interface-usePiTopBarPlace"></a>

**`usePiTopBarPlace`** · `src/frontend/features/pi/PiTopBar.tsx:358-365` · function · ×1 files · ×1 uses

```tsx
export function usePiTopBarPlace(): [placed: ReactNode, place: PiTopBarPlace]
```

The content placed in a bar and the place to provide as `PiTopBarPlaceContext`; a cleanup clears only its own content.

<a id="interface-usePlaceInPiTopBar"></a>

**`usePlaceInPiTopBar`** · `src/frontend/features/pi/PiTopBar.tsx:368-371` · function · ×1 files · ×1 uses

```tsx
export function usePlaceInPiTopBar(content: ReactNode): void
```

Hands `content` to the bar's place while the caller is mounted; `content` is memoized by the caller, a new node re-renders the bar.

<a id="interface-PiComposerUsage"></a>

**`PiComposerUsage`** · `src/frontend/features/pi/PiTopBar.tsx:308-318` · function · ×0 files · ×0 uses

```tsx
export function PiComposerUsage({ stats }: { stats: PiSessionStats | null })
```

The session's cached share and cost before the composer's dictation button, `0.16$ (0.40$) · 75% cached`.

<a id="interface-PiModelDropdown"></a>

**`PiModelDropdown`** · `src/frontend/features/pi/PiTopBar.tsx:164-174` · function · ×0 files · ×0 uses

```tsx
export function PiModelDropdown({ controls, modelProps, chatColumn, harnessChoice }: {
  controls: PiModelControls
  modelProps: PiCatalogProps
  chatColumn?: HTMLElement | null
  /** The session's harness, switchable in Manage models: Pi's bundles providers, any other's models are its own. */
  harnessChoice?: HarnessChoice
})
```

The session's model: the app's dropdown over the user's catalog (`modelProps`), as a chat's.

Pi sessions offer the catalog's Pi picks and open Manage models like a chat's. A proprietary harness offers the models kept for it in the
browser, and its Manage models lists every model the harness has to keep or drop. Its name collapses where it would cover `chatColumn`.
Nothing until the harness names its models.

<a id="interface-PiPanelHeader"></a>

**`PiPanelHeader`** · `src/frontend/features/pi/PiTopBar.tsx:94-100` · interface · ×0 files · ×0 uses

```tsx
export interface PiPanelHeader
```

What a side panel's bar shows: a Pi session's header or an agent thread's, which adds its harness choice.

<a id="interface-PiSessionControls"></a>

**`PiSessionControls`** · `src/frontend/features/pi/PiTopBar.tsx:69-73` · interface · ×0 files · ×0 uses

```tsx
export interface PiSessionControls extends PiModelControls
```

The session's model, thinking and usage.

<a id="interface-PiSessionStats"></a>

**`PiSessionStats`** · `src/frontend/features/pi/PiTopBar.tsx:45-55` · interface · ×0 files · ×0 uses

```tsx
export interface PiSessionStats
```

The session's cost and the current context window use the top bar reads (F3).

<a id="interface-PiTopBarPlace"></a>

**`PiTopBarPlace`** · `src/frontend/features/pi/PiTopBar.tsx:352` · type · ×0 files · ×0 uses

```tsx
export type PiTopBarPlace
```

Shows `content` in the bar's place until the returned cleanup clears it, unless other content took over meanwhile.

<a id="interface-PiUsage"></a>

**`PiUsage`** · `src/frontend/features/pi/PiTopBar.tsx:273-305` · function · ×0 files · ×0 uses

```tsx
export function PiUsage({ stats, context, harnessSessionId, activeAgents }: {
  stats: PiUsageStats | null
  context?: ContextBreakdown | null
  /** Shown in the breakdown. */
  harnessSessionId?: string | null
  activeAgents?: readonly FactoryAgentRow[]
})
```

The top bar's readout as one line, `⟳2 · 62.8k (6%)`: running factory agents (only while some run), context tokens and use (F3)
toned by `contextTone`. Cost and cached share are in `PiComposerUsage`. Nothing before Pi reports them.
With `context` the context part opens its breakdown (`ContextUsagePopover`). With `activeAgents` and an agent window host the count
opens the agents' rows.

<a id="interface-cacheHitRate"></a>

**`cacheHitRate`** · `src/frontend/features/pi/PiTopBar.tsx:221-225` · function · ×0 files · ×0 uses

```tsx
export function cacheHitRate(tokens: PiSessionStats["tokens"]): number | null
```

Share of the session's prompt tokens read from cache, null before any.

<a id="interface-formatSessionCost"></a>

**`formatSessionCost`** · `src/frontend/features/pi/PiTopBar.tsx:215-218` · function · ×0 files · ×0 uses

```tsx
export function formatSessionCost(cost: number, subCost: number | null): string
```

`521$ (486$)` or `0.16$ (0.40$)`: the main agent's cost, then its subagents' and factory tasks' in brackets, left out when they cost
nothing to the cent; whole dollars from 10$. An unknown `subCost` shows as the unknown mark: `0.16$ (?)`.

<a id="interface-piGatewayId"></a>

**`piGatewayId`** · `src/frontend/features/pi/PiTopBar.tsx:82-84` · function · ×0 files · ×0 uses

```tsx
export function piGatewayId(model: PiModel): string
```

The gateway's `<provider>/<id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's provider `gateway`
(pi-host's gateway, for providers the session has no key for) is already named so: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.
