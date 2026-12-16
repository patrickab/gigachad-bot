# `src/frontend/features/pi/PiTopBar.tsx`

A Pi tab's top bar and composer readouts: model and thinking controls, context use, session cost and cache share, the…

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
- [`src/frontend/features/pi/protocol.ts`](protocol.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../settings/ReasoningSelector.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/pi/HeldSession.tsx`](HeldSession.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiCatalogProps`](#interface-PiCatalogProps) | type | ×4 | ×4 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:49` |
| [`PiRepoLabel`](#interface-PiRepoLabel) | function | ×2 | ×3 | The mount a composer runs in, after its state: a `tone` dot, or `mark` (e.g. the session's live dot) when given. | `src/frontend/features/pi/PiTopBar.tsx:257-273` |
| [`PiSessionHeader`](#interface-PiSessionHeader) | interface | ×2 | ×5 | What a session view's header shows. | `src/frontend/features/pi/PiTopBar.tsx:67-77` |
| [`PiComposerUsage`](#interface-PiComposerUsage) | function | ×1 | ×1 | The session's cached share and cost before the composer's dictation button, `0.16$ (0.40$) · 75% cached`. | `src/frontend/features/pi/PiTopBar.tsx:204-214` |
| [`PiModelControls`](#interface-PiModelControls) | interface | ×1 | ×1 | The session's model and thinking level as a header shows and changes them, with every model Pi offers it… | `src/frontend/features/pi/PiTopBar.tsx:31-39` |
| [`PiPanelBar`](#interface-PiPanelBar) | function | ×1 | ×1 | The header of a session in a side panel (a workbench chat), ordered like a chat's top bar: live dot, thinking, model,… | `src/frontend/features/pi/PiTopBar.tsx:279-292` |
| [`PiSessionControls`](#interface-PiSessionControls) | interface | ×1 | ×1 | The session's model, thinking and usage. | `src/frontend/features/pi/PiTopBar.tsx:42-46` |
| [`PiTopBar`](#interface-PiTopBar) | function | ×1 | ×4 | A Pi tab's controls in the tab's top bar, placed like a chat's: thinking, then the model, the context readout at the… | `src/frontend/features/pi/PiTopBar.tsx:239-249` |
| [`PiTopBarSlots`](#interface-PiTopBarSlots) | interface | ×1 | ×2 | The tab top bar's places a Pi tab fills, where a chat's bar has its reasoning selector, model dropdown and context… | `src/frontend/features/pi/PiTopBar.tsx:217-222` |
| [`piGatewayId`](#interface-piGatewayId) | function | ×1 | ×4 | The gateway's `&lt;provider>/&lt;id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's… | `src/frontend/features/pi/PiTopBar.tsx:55-57` |
| [`piModelFor`](#interface-piModelFor) | function | ×1 | ×2 | The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session… | `src/frontend/features/pi/PiTopBar.tsx:60-64` |
| [`PiModelDropdown`](#interface-PiModelDropdown) | function | ×0 | ×0 | The session's model: the app's dropdown over the user's catalog (`modelProps`), as a chat's. | `src/frontend/features/pi/PiTopBar.tsx:91-107` |
| [`PiThinkingSelector`](#interface-PiThinkingSelector) | function | ×0 | ×0 | The session's thinking level: the chats' reasoning selector over the model's ladder. Nothing for a model without… | `src/frontend/features/pi/PiTopBar.tsx:80-83` |
| [`PiUsage`](#interface-PiUsage) | function | ×0 | ×0 | The top bar's readout as one line, `⟳2 · 62.8k (6%)`: running factory agents (only while some run), context tokens and… | `src/frontend/features/pi/PiTopBar.tsx:175-201` |
| [`cacheHitRate`](#interface-cacheHitRate) | function | ×0 | ×0 | Share of the session's prompt tokens read from cache, null before any. | `src/frontend/features/pi/PiTopBar.tsx:123-127` |
| [`formatSessionCost`](#interface-formatSessionCost) | function | ×0 | ×0 | `521$ (486$)` or `0.16$ (0.40$)`: the main agent's cost, then its subagents' and factory tasks' in brackets, left out… | `src/frontend/features/pi/PiTopBar.tsx:117-120` |

<a id="interface-PiCatalogProps"></a>

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:49` · type · ×4 files · ×4 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

<a id="interface-PiRepoLabel"></a>

**`PiRepoLabel`** · `src/frontend/features/pi/PiTopBar.tsx:257-273` · function · ×2 files · ×3 uses

```tsx
export function PiRepoLabel({ repo, tone, mark }: { repo: string; tone?: StatusTone; mark?: ReactNode })
```

The mount a composer runs in, after its state: a `tone` dot, or `mark` (e.g. the session's live dot) when given.

- A repo with a `.docs` folder makes its name a button that opens the docs' wiki view (./RepoWiki) in the file panel

<a id="interface-PiSessionHeader"></a>

**`PiSessionHeader`** · `src/frontend/features/pi/PiTopBar.tsx:67-77` · interface · ×2 files · ×5 uses

```tsx
export interface PiSessionHeader
```

What a session view's header shows.

<a id="interface-PiComposerUsage"></a>

**`PiComposerUsage`** · `src/frontend/features/pi/PiTopBar.tsx:204-214` · function · ×1 files · ×1 uses

```tsx
export function PiComposerUsage({ stats }: { stats: PiSessionStats | null })
```

The session's cached share and cost before the composer's dictation button, `0.16$ (0.40$) · 75% cached`.

<a id="interface-PiModelControls"></a>

**`PiModelControls`** · `src/frontend/features/pi/PiTopBar.tsx:31-39` · interface · ×1 files · ×1 uses

```tsx
export interface PiModelControls
```

The session's model and thinking level as a header shows and changes them, with every model Pi offers it (`get_available_models`).

<a id="interface-PiPanelBar"></a>

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:279-292` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiSessionHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The header of a session in a side panel (a workbench chat), ordered like a chat's top bar: live dot, thinking, model, then
the context readout and `actions`.

<a id="interface-PiSessionControls"></a>

**`PiSessionControls`** · `src/frontend/features/pi/PiTopBar.tsx:42-46` · interface · ×1 files · ×1 uses

```tsx
export interface PiSessionControls extends PiModelControls
```

The session's model, thinking and usage.

<a id="interface-PiTopBar"></a>

**`PiTopBar`** · `src/frontend/features/pi/PiTopBar.tsx:239-249` · function · ×1 files · ×4 uses

```tsx
export function PiTopBar({ slots, header, controls, modelProps }: { slots: PiTopBarSlots; header: PiSessionHeader | null; controls?: PiModelControls; modelProps: PiCatalogProps })
```

A Pi tab's controls in the tab's top bar, placed like a chat's: thinking, then the model, the context readout at the right.

They show the running session's (`header`), or before it runs `controls`, what a new session starts on.

<a id="interface-PiTopBarSlots"></a>

**`PiTopBarSlots`** · `src/frontend/features/pi/PiTopBar.tsx:217-222` · interface · ×1 files · ×2 uses

```tsx
export interface PiTopBarSlots
```

The tab top bar's places a Pi tab fills, where a chat's bar has its reasoning selector, model dropdown and context readout.

<a id="interface-piGatewayId"></a>

**`piGatewayId`** · `src/frontend/features/pi/PiTopBar.tsx:55-57` · function · ×1 files · ×4 uses

```tsx
export function piGatewayId(model: PiModel): string
```

The gateway's `<provider>/<id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's provider `gateway`
(pi-host's gateway, for providers the session has no key for) is already named so: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.

<a id="interface-piModelFor"></a>

**`piModelFor`** · `src/frontend/features/pi/PiTopBar.tsx:60-64` · function · ×1 files · ×2 uses

```tsx
export function piModelFor(models: PiModel[], selector: string): PiModel | null
```

The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session offers none.

<a id="interface-PiModelDropdown"></a>

**`PiModelDropdown`** · `src/frontend/features/pi/PiTopBar.tsx:91-107` · function · ×0 files · ×0 uses

```tsx
export function PiModelDropdown({ controls, modelProps, chatColumn }: { controls: PiModelControls; modelProps: PiCatalogProps; chatColumn?: HTMLElement | null })
```

The session's model: the app's dropdown over the user's catalog (`modelProps`), as a chat's.

It offers the catalog models Pi offers the session, shows the session's model by its catalog selector, and opens Manage models and default
models like a chat's. Its name collapses where it would cover `chatColumn`. Nothing until Pi names its models.

<a id="interface-PiThinkingSelector"></a>

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:80-83` · function · ×0 files · ×0 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The session's thinking level: the chats' reasoning selector over the model's ladder. Nothing for a model without reasoning (`["off"]`).

<a id="interface-PiUsage"></a>

**`PiUsage`** · `src/frontend/features/pi/PiTopBar.tsx:175-201` · function · ×0 files · ×0 uses

```tsx
export function PiUsage({ stats, context, activeAgents }: { stats: PiSessionStats | null; context?: ContextBreakdown | null; activeAgents?: readonly FactoryAgentRow[] })
```

The top bar's readout as one line, `⟳2 · 62.8k (6%)`: running factory agents (only while some run), context tokens and use (F3)
toned by `contextTone`. Cost and cached share are in `PiComposerUsage`. Nothing before Pi reports them.
With `context` the context part opens its breakdown (`ContextUsagePopover`); with `activeAgents` and an agent window host the count
opens the agents' rows.

<a id="interface-cacheHitRate"></a>

**`cacheHitRate`** · `src/frontend/features/pi/PiTopBar.tsx:123-127` · function · ×0 files · ×0 uses

```tsx
export function cacheHitRate(tokens: PiSessionStats["tokens"]): number | null
```

Share of the session's prompt tokens read from cache, null before any.

<a id="interface-formatSessionCost"></a>

**`formatSessionCost`** · `src/frontend/features/pi/PiTopBar.tsx:117-120` · function · ×0 files · ×0 uses

```tsx
export function formatSessionCost(cost: number, subCost: number | null): string
```

`521$ (486$)` or `0.16$ (0.40$)`: the main agent's cost, then its subagents' and factory tasks' in brackets, left out when they cost
nothing to the cent; whole dollars from 10$. An unknown `subCost` shows as the unknown mark: `0.16$ (?)`.
