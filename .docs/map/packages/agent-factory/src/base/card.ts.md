# `packages/agent-factory/src/base/card.ts`

Defines the card: the one data shape in which every factory event is shown to people and clients.

A card is the readable form of an event such as a finished wave, a blocked task, a landed plan or a decision. This file holds only the shape and its builder; which card an event gets, and its wording, is decided in the factory's views.

Provides:
- Contract `cards`, version 1: a renderer ignores fields it does not know
- Cards without undefined, null or empty-text fields and without empty lists, so one survives a JSON round trip unchanged

Invariants:
- The card's own `cost` is in whole cents; every other cost, such as a specification's, is in unrounded dollars
- A title is one line without a `factory:` prefix
- `answers` holds the notice key of the card a decision settles

Facts:
- Empty fields are stripped at the top level and one level down in specifications only; other nested objects must be built clean by the caller
- `summary` has two forms told apart by value: a string is a merged wave's Markdown for the user, to be shown whole and unfolded, an array the sections of a plan card

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](../actions/actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](../actions/actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-decisions.ts`](../actions/actions-decisions.ts.md)
- [`packages/agent-factory/src/actions/actions-graph.ts`](../actions/actions-graph.ts.md)
- [`packages/agent-factory/src/actions/actions-help.ts`](../actions/actions-help.ts.md)
- [`packages/agent-factory/src/actions/actions-map.ts`](../actions/actions-map.ts.md)
- [`packages/agent-factory/src/actions/actions-planner.ts`](../actions/actions-planner.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](../pi/cards-tui.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](../plan/link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-links.ts`](../plan/plan-links.ts.md)
- [`packages/agent-factory/src/stats/insights-card.ts`](../stats/insights-card.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`card`](#interface-card) | function | ×23 | ×79 | The card with no undefined field, no empty list and no empty text, inside its specifications too. | `packages/agent-factory/src/base/card.ts:77-82` |
| [`FactoryCard`](#interface-FactoryCard) | interface | ×13 | ×61 | Version 1 (contract `cards`). A renderer ignores fields it does not know. | `packages/agent-factory/src/base/card.ts:32-67` |
| [`CardRow`](#interface-CardRow) | type | ×5 | ×15 |  | `packages/agent-factory/src/base/card.ts:9` |
| [`CardFinding`](#interface-CardFinding) | type | ×2 | ×5 |  | `packages/agent-factory/src/base/card.ts:10` |
| [`CardTask`](#interface-CardTask) | type | ×2 | ×3 | A wave's task; `commit` the one it landed, absent when it landed none. | `packages/agent-factory/src/base/card.ts:14` |
| [`CardKind`](#interface-CardKind) | type | ×1 | ×2 | The card model: the one view model of every factory event (contract `cards`), its types and `card()`, which builds one.… | `packages/agent-factory/src/base/card.ts:7` |
| [`CardSection`](#interface-CardSection) | type | ×1 | ×4 | One section of a plan's summary; `items` is never empty. | `packages/agent-factory/src/base/card.ts:29` |
| [`CardSpecification`](#interface-CardSpecification) | type | ×1 | ×1 | One specification of a landed plan; `cost` in DOLLARS, unlike `FactoryCard.cost`. | `packages/agent-factory/src/base/card.ts:16-27` |
| [`CardTone`](#interface-CardTone) | type | ×1 | ×5 |  | `packages/agent-factory/src/base/card.ts:8` |
| [`CardCommit`](#interface-CardCommit) | type | ×0 | ×0 | A commit: `sha` short (8 characters), `subject` its subject line. | `packages/agent-factory/src/base/card.ts:12` |

<a id="interface-card"></a>

**`card`** · `packages/agent-factory/src/base/card.ts:77-82` · function · ×23 files · ×79 uses

```ts
export function card(kind: CardKind, tone: CardTone, title: string, draft: Draft = {}): FactoryCard
```

The card with no undefined field, no empty list and no empty text, inside its specifications too.

<a id="interface-FactoryCard"></a>

**`FactoryCard`** · `packages/agent-factory/src/base/card.ts:32-67` · interface · ×13 files · ×61 uses

```ts
export interface FactoryCard
```

Version 1 (contract `cards`). A renderer ignores fields it does not know.

<a id="interface-CardRow"></a>

**`CardRow`** · `packages/agent-factory/src/base/card.ts:9` · type · ×5 files · ×15 uses

```ts
export type CardRow
```

<a id="interface-CardFinding"></a>

**`CardFinding`** · `packages/agent-factory/src/base/card.ts:10` · type · ×2 files · ×5 uses

```ts
export type CardFinding
```

<a id="interface-CardTask"></a>

**`CardTask`** · `packages/agent-factory/src/base/card.ts:14` · type · ×2 files · ×3 uses

```ts
export type CardTask
```

A wave's task; `commit` the one it landed, absent when it landed none.

<a id="interface-CardKind"></a>

**`CardKind`** · `packages/agent-factory/src/base/card.ts:7` · type · ×1 files · ×2 uses

```ts
export type CardKind
```

The card model: the one view model of every factory event (contract `cards`), its types and `card()`, which builds one.
The cards of each event and their text live in `views/cards.ts`; every area may import the model.
- `FactoryCard.cost` is in cents, every other cost in unrounded dollars. A card has no undefined field and no empty
  list: it survives a JSON round trip unchanged

<a id="interface-CardSection"></a>

**`CardSection`** · `packages/agent-factory/src/base/card.ts:29` · type · ×1 files · ×4 uses

```ts
export type CardSection
```

One section of a plan's summary; `items` is never empty.

<a id="interface-CardSpecification"></a>

**`CardSpecification`** · `packages/agent-factory/src/base/card.ts:16-27` · type · ×1 files · ×1 uses

```ts
export type CardSpecification
```

One specification of a landed plan; `cost` in DOLLARS, unlike `FactoryCard.cost`.

<a id="interface-CardTone"></a>

**`CardTone`** · `packages/agent-factory/src/base/card.ts:8` · type · ×1 files · ×5 uses

```ts
export type CardTone
```

<a id="interface-CardCommit"></a>

**`CardCommit`** · `packages/agent-factory/src/base/card.ts:12` · type · ×0 files · ×0 uses

```ts
export type CardCommit
```

A commit: `sha` short (8 characters), `subject` its subject line.
