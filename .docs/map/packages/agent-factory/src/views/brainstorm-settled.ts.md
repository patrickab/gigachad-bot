# `packages/agent-factory/src/views/brainstorm-settled.ts`

Splits the brainstorm answer into what is live and one part per ended plan, loaded only when a view opens it.

Consumes:
- The whole brainstorm answer; it reads nothing else

Provides:
- The answer of `brainstorm.get` with `foldEnded`, with a summary and a change key per ended plan
- The parts of the ended plans asked for, for `brainstorm.details`

Invariants:
- The slim answer and the parts together hold every item and node of the whole answer

Facts:
- Ideas, questions, decisions, plans and specifications stay in the slim answer with their texts, ended or not: only waves, tasks, agents, points and feedback move into parts
- A work node of an ended plan that a node outside its part names in `after` or `waitsFor` stays in the slim answer's `work` too, with its holders below the plan
- It cuts a finished answer, so it saves bytes and no computing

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
| [`planDetails`](#interface-planDetails) | function | ×2 | ×2 | The parts of the ended plans among `planIds`. | `packages/agent-factory/src/views/brainstorm-settled.ts:138-142` |
| [`slimAnswer`](#interface-slimAnswer) | function | ×2 | ×2 | The answer of `brainstorm.get` with `foldEnded`. | `packages/agent-factory/src/views/brainstorm-settled.ts:120-135` |

<a id="interface-planDetails"></a>

**`planDetails`** · `packages/agent-factory/src/views/brainstorm-settled.ts:138-142` · function · ×2 files · ×2 uses

```ts
export function planDetails(answer: BrainstormAnswer, planIds: readonly string[]): BrainstormDetails["plans"]
```

The parts of the ended plans among `planIds`.

<a id="interface-slimAnswer"></a>

**`slimAnswer`** · `packages/agent-factory/src/views/brainstorm-settled.ts:120-135` · function · ×2 files · ×2 uses

```ts
export function slimAnswer(answer: BrainstormAnswer): BrainstormSlimAnswer
```

The answer of `brainstorm.get` with `foldEnded`.
