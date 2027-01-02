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
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](../pi/cards-tui.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](../plan/link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-notes.ts`](../plan/plan-notes.ts.md)
- [`packages/agent-factory/src/stats/insights-card.ts`](../stats/insights-card.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`card`](#interface-card) | function | ×21 | ×77 | The card with no undefined field, no empty list and no empty text, inside its specifications too. | `packages/agent-factory/src/base/card.ts:82-87` |
| [`FactoryCard`](#interface-FactoryCard) | interface | ×15 | ×65 | Version 1 (contract `cards`). A renderer ignores fields it does not know. | `packages/agent-factory/src/base/card.ts:37-72` |
| [`CardRow`](#interface-CardRow) | type | ×7 | ×21 |  | `packages/agent-factory/src/base/card.ts:14` |
| [`BRAINSTORM_DIFF`](#interface-BRAINSTORM_DIFF) | constant | ×2 | ×3 | The type of the session message whose card shows what changed in the session's brainstorm. | `packages/agent-factory/src/base/card.ts:10` |
| [`CardFinding`](#interface-CardFinding) | type | ×2 | ×3 |  | `packages/agent-factory/src/base/card.ts:15` |
| [`CardTask`](#interface-CardTask) | type | ×2 | ×3 | A wave's task; `commit` the one it landed, absent when it landed none. | `packages/agent-factory/src/base/card.ts:19` |
| [`CardTone`](#interface-CardTone) | type | ×2 | ×5 |  | `packages/agent-factory/src/base/card.ts:13` |
| [`CardKind`](#interface-CardKind) | type | ×1 | ×2 |  | `packages/agent-factory/src/base/card.ts:12` |
| [`CardSection`](#interface-CardSection) | type | ×1 | ×4 | One section of a plan's summary; `items` is never empty. | `packages/agent-factory/src/base/card.ts:34` |
| [`CardSpecification`](#interface-CardSpecification) | type | ×1 | ×1 | One specification of a landed plan; `cost` in DOLLARS, unlike `FactoryCard.cost`. | `packages/agent-factory/src/base/card.ts:21-32` |
| [`CardCommit`](#interface-CardCommit) | type | ×0 | ×0 | A commit: `sha` short (8 characters), `subject` its subject line. | `packages/agent-factory/src/base/card.ts:17` |

<a id="interface-card"></a>

**`card`** · `packages/agent-factory/src/base/card.ts:82-87` · function · ×21 files · ×77 uses

```ts
export function card(kind: CardKind, tone: CardTone, title: string, draft: Draft = {}): FactoryCard
```

The card with no undefined field, no empty list and no empty text, inside its specifications too.

<a id="interface-FactoryCard"></a>

**`FactoryCard`** · `packages/agent-factory/src/base/card.ts:37-72` · interface · ×15 files · ×65 uses

```ts
export interface FactoryCard
```

Version 1 (contract `cards`). A renderer ignores fields it does not know.

<a id="interface-CardRow"></a>

**`CardRow`** · `packages/agent-factory/src/base/card.ts:14` · type · ×7 files · ×21 uses

```ts
export type CardRow
```

<a id="interface-BRAINSTORM_DIFF"></a>

**`BRAINSTORM_DIFF`** · `packages/agent-factory/src/base/card.ts:10` · constant · ×2 files · ×3 uses

```ts
export const BRAINSTORM_DIFF
```

The type of the session message whose card shows what changed in the session's brainstorm.

<a id="interface-CardFinding"></a>

**`CardFinding`** · `packages/agent-factory/src/base/card.ts:15` · type · ×2 files · ×3 uses

```ts
export type CardFinding
```

<a id="interface-CardTask"></a>

**`CardTask`** · `packages/agent-factory/src/base/card.ts:19` · type · ×2 files · ×3 uses

```ts
export type CardTask
```

A wave's task; `commit` the one it landed, absent when it landed none.

<a id="interface-CardTone"></a>

**`CardTone`** · `packages/agent-factory/src/base/card.ts:13` · type · ×2 files · ×5 uses

```ts
export type CardTone
```

<a id="interface-CardKind"></a>

**`CardKind`** · `packages/agent-factory/src/base/card.ts:12` · type · ×1 files · ×2 uses

```ts
export type CardKind
```

<a id="interface-CardSection"></a>

**`CardSection`** · `packages/agent-factory/src/base/card.ts:34` · type · ×1 files · ×4 uses

```ts
export type CardSection
```

One section of a plan's summary; `items` is never empty.

<a id="interface-CardSpecification"></a>

**`CardSpecification`** · `packages/agent-factory/src/base/card.ts:21-32` · type · ×1 files · ×1 uses

```ts
export type CardSpecification
```

One specification of a landed plan; `cost` in DOLLARS, unlike `FactoryCard.cost`.

<a id="interface-CardCommit"></a>

**`CardCommit`** · `packages/agent-factory/src/base/card.ts:17` · type · ×0 files · ×0 uses

```ts
export type CardCommit
```

A commit: `sha` short (8 characters), `subject` its subject line.
