# `packages/agent-factory/src/views/brainstorm-settled.ts`

Splits the settled part off a `brainstorm.get` answer, so that a reader who polls gets it once: the waves, tasks,…

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`splitSettled`](#interface-splitSettled) | function | ×1 | ×1 | `held`: the key of the settled part the caller holds, empty for none. | `packages/agent-factory/src/views/brainstorm-settled.ts:20-40` |

<a id="interface-splitSettled"></a>

**`splitSettled`** · `packages/agent-factory/src/views/brainstorm-settled.ts:20-40` · function · ×1 files · ×1 uses

```ts
export function splitSettled(answer: BrainstormAnswer, held: string): BrainstormSplitAnswer
```

`held`: the key of the settled part the caller holds, empty for none.
