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
- A comment says the kept models live in the browser; the code stores them in the per-user setting
- A harness counts as single-provider when all its models name it as their provider; it then gets one tab and its own Manage models
- With nothing kept yet, a single-provider harness offers all its models; once the user has dropped every one, its list is empty
- The model dropdown stays available without models while a harness choice exists, so a person can still switch away
- Cost in brackets is that of subagents and factory agents: left out below half a cent or when null, and absent in docked threads
- Active agents open as a list only with an agent window host; otherwise only the count shows
- The repository label is a button only when the repository has a docs folder

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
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
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiCatalogProps`](#interface-PiCatalogProps) | type | ×4 | ×6 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:57` |
| [`HarnessChoice`](../settings/ModelDropdown.tsx.md#interface-HarnessChoice) | re-export | ×2 | ×6 | from src/frontend/features/settings/ModelDropdown.tsx | `src/frontend/features/pi/PiTopBar.tsx:20` |
| [`PiModelControls`](#interface-PiModelControls) | interface | ×2 | ×3 | The session's model and thinking level as a header shows and changes them, with every model Pi offers it… | `src/frontend/features/pi/PiTopBar.tsx:46-54` |
| [`PiTopBarHeader`](#interface-PiTopBarHeader) | type | ×2 | ×2 | What a Pi tab's top bar shows of a running session or thread: a panel's header plus the turn column and the Factory… | `src/frontend/features/pi/PiTopBar.tsx:371-376` |
| [`PiPanelBar`](#interface-PiPanelBar) | function | ×1 | ×1 | The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar:… | `src/frontend/features/pi/PiTopBar.tsx:381-394` |
| [`PiRepoLabel`](#interface-PiRepoLabel) | function | ×1 | ×2 | The mount a composer runs in, after its state: a `tone` dot, or `mark` (e.g. the session's live dot) when given. | `src/frontend/features/pi/PiTopBar.tsx:352-368` |
| [`PiThinkingSelector`](#interface-PiThinkingSelector) | function | ×1 | ×1 | The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model… | `src/frontend/features/pi/PiTopBar.tsx:87-90` |
| [`PiTopBar`](#interface-PiTopBar) | function | ×1 | ×3 | A Pi tab's controls in the tab's top bar, one pill per control: harness, thinking, model, then the context readout at… | `src/frontend/features/pi/PiTopBar.tsx:327-344` |
| [`PiTopBarSlots`](#interface-PiTopBarSlots) | interface | ×1 | ×4 | The tab top bar's places a Pi tab fills: one pill each for the harness, the thinking level and the model, then where a… | `src/frontend/features/pi/PiTopBar.tsx:304-310` |
| [`PiUsageStats`](#interface-PiUsageStats) | interface | ×1 | ×1 | What the top bar's readout reads of a session: its working agents and the current context window use (F3). | `src/frontend/features/pi/PiTopBar.tsx:38-43` |
| [`ThreadComposerUsage`](#interface-ThreadComposerUsage) | function | ×1 | ×1 | An agent thread's cost and cached share before the composer's dictation button; nothing until its usage is read.… | `src/frontend/features/pi/PiTopBar.tsx:285-298` |
| [`piModelFor`](#interface-piModelFor) | function | ×1 | ×1 | The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session… | `src/frontend/features/pi/PiTopBar.tsx:68-72` |
| [`useHarnessModelPicking`](#interface-useHarnessModelPicking) | function | ×1 | ×1 | What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a… | `src/frontend/features/pi/PiTopBar.tsx:163-186` |
| [`PiModelDropdown`](#interface-PiModelDropdown) | function | ×0 | ×0 | The session's model: the app's dropdown over the user's catalog (`modelProps`), as a chat's. | `src/frontend/features/pi/PiTopBar.tsx:145-155` |
| [`PiPanelHeader`](#interface-PiPanelHeader) | interface | ×0 | ×0 | What a side panel's bar shows: a Pi session's header or an agent thread's, which adds its harness choice. | `src/frontend/features/pi/PiTopBar.tsx:75-81` |
| [`PiUsage`](#interface-PiUsage) | function | ×0 | ×0 | The top bar's readout as one line, `⟳2 · 62.8k (6%)`: running factory agents (only while some run), context tokens and… | `src/frontend/features/pi/PiTopBar.tsx:247-279` |
| [`formatSessionCost`](#interface-formatSessionCost) | function | ×0 | ×0 | `521$ (486$)` or `0.16$ (0.40$)`: the main agent's cost, then its subagents' and factory tasks' in brackets, left out… | `src/frontend/features/pi/PiTopBar.tsx:196-199` |
| [`piGatewayId`](#interface-piGatewayId) | function | ×0 | ×0 | The gateway's `&lt;provider>/&lt;id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's… | `src/frontend/features/pi/PiTopBar.tsx:63-65` |

<a id="interface-PiCatalogProps"></a>

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:57` · type · ×4 files · ×6 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

<a id="interface-HarnessChoice"></a>

**`HarnessChoice`** · `src/frontend/features/pi/PiTopBar.tsx:20` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/features/settings/ModelDropdown.tsx`](../settings/ModelDropdown.tsx.md#interface-HarnessChoice)

<a id="interface-PiModelControls"></a>

**`PiModelControls`** · `src/frontend/features/pi/PiTopBar.tsx:46-54` · interface · ×2 files · ×3 uses

```tsx
export interface PiModelControls
```

The session's model and thinking level as a header shows and changes them, with every model Pi offers it (`get_available_models`).

<a id="interface-PiTopBarHeader"></a>

**`PiTopBarHeader`** · `src/frontend/features/pi/PiTopBar.tsx:371-376` · type · ×2 files · ×2 uses

```tsx
export type PiTopBarHeader
```

What a Pi tab's top bar shows of a running session or thread: a panel's header plus the turn column and the Factory button.

<a id="interface-PiPanelBar"></a>

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:381-394` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar: live dot, harness
(a thread's, when it has a choice), thinking, model, then the context readout and `actions`.

<a id="interface-PiRepoLabel"></a>

**`PiRepoLabel`** · `src/frontend/features/pi/PiTopBar.tsx:352-368` · function · ×1 files · ×2 uses

```tsx
export function PiRepoLabel({ repo, tone, mark }: { repo: string; tone?: StatusTone; mark?: ReactNode })
```

The mount a composer runs in, after its state: a `tone` dot, or `mark` (e.g. the session's live dot) when given.

- A repo with a `.docs` folder makes its name a button that opens the docs' wiki view (./RepoWiki) in the file panel

<a id="interface-PiThinkingSelector"></a>

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:87-90` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model pills beside it.
Nothing for a model without reasoning (`["off"]`).

<a id="interface-PiTopBar"></a>

**`PiTopBar`** · `src/frontend/features/pi/PiTopBar.tsx:327-344` · function · ×1 files · ×3 uses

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

<a id="interface-PiTopBarSlots"></a>

**`PiTopBarSlots`** · `src/frontend/features/pi/PiTopBar.tsx:304-310` · interface · ×1 files · ×4 uses

```tsx
export interface PiTopBarSlots
```

The tab top bar's places a Pi tab fills: one pill each for the harness, the thinking level and the model, then where a chat's bar has
its reasoning selector, model dropdown and context readout.

<a id="interface-PiUsageStats"></a>

**`PiUsageStats`** · `src/frontend/features/pi/PiTopBar.tsx:38-43` · interface · ×1 files · ×1 uses

```tsx
export interface PiUsageStats
```

What the top bar's readout reads of a session: its working agents and the current context window use (F3).

<a id="interface-ThreadComposerUsage"></a>

**`ThreadComposerUsage`** · `src/frontend/features/pi/PiTopBar.tsx:285-298` · function · ×1 files · ×1 uses

```tsx
export function ThreadComposerUsage({ threadId, subCost = null }: { threadId: string; subCost?: number | null })
```

An agent thread's cost and cached share before the composer's dictation button; nothing until its usage is read.
`subCost` (its subagents' and factory agents') shows in brackets, none while it is null or absent.

<a id="interface-piModelFor"></a>

**`piModelFor`** · `src/frontend/features/pi/PiTopBar.tsx:68-72` · function · ×1 files · ×1 uses

```tsx
export function piModelFor(models: PiModel[], selector: string): PiModel | null
```

The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session offers none.

<a id="interface-useHarnessModelPicking"></a>

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:163-186` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a proprietary
harness, its own Manage models. Null without controls, and without models unless the harness can still be switched away.

A hook, not a component, so a bar that swaps between a chat's model and a harness's keeps one dropdown, open across the switch.

<a id="interface-PiModelDropdown"></a>

**`PiModelDropdown`** · `src/frontend/features/pi/PiTopBar.tsx:145-155` · function · ×0 files · ×0 uses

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

**`PiPanelHeader`** · `src/frontend/features/pi/PiTopBar.tsx:75-81` · interface · ×0 files · ×0 uses

```tsx
export interface PiPanelHeader
```

What a side panel's bar shows: a Pi session's header or an agent thread's, which adds its harness choice.

<a id="interface-PiUsage"></a>

**`PiUsage`** · `src/frontend/features/pi/PiTopBar.tsx:247-279` · function · ×0 files · ×0 uses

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
toned by `contextTone`. Cost and cached share are in `ThreadComposerUsage`. Nothing before Pi reports them.
With `context` the context part opens its breakdown (`ContextUsagePopover`). With `activeAgents` and an agent window host the count
opens the agents' rows.

<a id="interface-formatSessionCost"></a>

**`formatSessionCost`** · `src/frontend/features/pi/PiTopBar.tsx:196-199` · function · ×0 files · ×0 uses

```tsx
export function formatSessionCost(cost: number, subCost: number | null): string
```

`521$ (486$)` or `0.16$ (0.40$)`: the main agent's cost, then its subagents' and factory tasks' in brackets, left out when they cost
nothing to the cent; whole dollars from 10$. An unknown `subCost` shows as the unknown mark: `0.16$ (?)`.

<a id="interface-piGatewayId"></a>

**`piGatewayId`** · `src/frontend/features/pi/PiTopBar.tsx:63-65` · function · ×0 files · ×0 uses

```tsx
export function piGatewayId(model: PiModel): string
```

The gateway's `<provider>/<id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's provider `gateway`
(genai-host's gateway, for providers the session has no key for) is already named so: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.
