# `packages/agent-factory/src/views/brainstorm-settled.ts`

Splits a `brainstorm.get` answer for a reader that shows it closed first: the slim answer and the part of each ended…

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
| [`planDetails`](#interface-planDetails) | function | ×2 | ×2 | The parts of the ended plans among `planIds`. | `packages/agent-factory/src/views/brainstorm-settled.ts:137-141` |
| [`slimAnswer`](#interface-slimAnswer) | function | ×2 | ×2 | The answer of `brainstorm.get` with `foldEnded`. | `packages/agent-factory/src/views/brainstorm-settled.ts:119-134` |

<a id="interface-planDetails"></a>

**`planDetails`** · `packages/agent-factory/src/views/brainstorm-settled.ts:137-141` · function · ×2 files · ×2 uses

```ts
export function planDetails(answer: BrainstormAnswer, planIds: readonly string[]): BrainstormDetails["plans"]
```

The parts of the ended plans among `planIds`.

<a id="interface-slimAnswer"></a>

**`slimAnswer`** · `packages/agent-factory/src/views/brainstorm-settled.ts:119-134` · function · ×2 files · ×2 uses

```ts
export function slimAnswer(answer: BrainstormAnswer): BrainstormSlimAnswer
```

The answer of `brainstorm.get` with `foldEnded`.
