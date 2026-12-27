# `packages/agent-factory/src/views/brainstorm-settled.ts`

Splits a `brainstorm.get` answer for a reader that shows it closed first: the slim answer, the part of each ended plan…

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`itemTexts`](#interface-itemTexts) | function | ×2 | ×2 | The long texts of the items among `itemIds`; an item of a record without such fields has none. | `packages/agent-factory/src/views/brainstorm-settled.ts:154-164` |
| [`planDetails`](#interface-planDetails) | function | ×2 | ×2 | The parts of the ended plans among `planIds`. | `packages/agent-factory/src/views/brainstorm-settled.ts:147-151` |
| [`slimAnswer`](#interface-slimAnswer) | function | ×2 | ×2 | The answer of `brainstorm.get` with `slim`. | `packages/agent-factory/src/views/brainstorm-settled.ts:129-144` |

<a id="interface-itemTexts"></a>

**`itemTexts`** · `packages/agent-factory/src/views/brainstorm-settled.ts:154-164` · function · ×2 files · ×2 uses

```ts
export function itemTexts(logs: BrainstormLook["logs"], itemIds: readonly string[]): BrainstormDetails["texts"]
```

The long texts of the items among `itemIds`; an item of a record without such fields has none.

<a id="interface-planDetails"></a>

**`planDetails`** · `packages/agent-factory/src/views/brainstorm-settled.ts:147-151` · function · ×2 files · ×2 uses

```ts
export function planDetails(answer: BrainstormAnswer, planIds: readonly string[]): BrainstormDetails["plans"]
```

The parts of the ended plans among `planIds`.

<a id="interface-slimAnswer"></a>

**`slimAnswer`** · `packages/agent-factory/src/views/brainstorm-settled.ts:129-144` · function · ×2 files · ×2 uses

```ts
export function slimAnswer(answer: BrainstormAnswer): BrainstormSlimAnswer
```

The answer of `brainstorm.get` with `slim`.
