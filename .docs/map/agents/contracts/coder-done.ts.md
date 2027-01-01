# `agents/contracts/coder-done.ts`

Defines the report a coder or documenter hands over when its work ends or is stopped, its commit message included.

The wave's orchestrator, the factory's code and the next reviewer read it to learn what was done and what is left. The factory also commits the task with the bullets and title it holds, so no other agent describes the change.

Consumes:
- The shared finding answer shape
- The commit title, history voice and changelog rules of `commit-message.ts`

Provides:
- The `coder_done` hand-over: `done` and `open_points` are required; commit bullets (`changes`), title, changelog entry, findings, answers, deviations, unverified points and unfinished files are optional

Facts:
- The schema keeps `changes`, `title`, `changelog` and `unfinished` optional; the receiver (`src/task/coder-hand-over.ts` of the factory) requires them where the round's state calls for them
- `changes` describes the task's whole change and replaces the earlier list, also after a fix round; [] means nothing changed
- A non-empty `open_points` wakes the orchestrator, as its description tells the agent
- A finding left out of `findings` counts as open

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/commit-message.ts`](commit-message.ts.md)
- [`agents/contracts/contract.ts`](contract.ts.md)
- [`agents/contracts/shapes.ts`](shapes.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CODER_DONE`](#interface-CODER_DONE) | constant | ×1 | ×2 |  | `agents/contracts/coder-done.ts:82-86` |
| [`CoderDone`](#interface-CoderDone) | type | ×1 | ×0 |  | `agents/contracts/coder-done.ts:80` |

<a id="interface-CODER_DONE"></a>

**`CODER_DONE`** · `agents/contracts/coder-done.ts:82-86` · constant · ×1 files · ×2 uses

```ts
export const CODER_DONE: AgentContract<CoderDone>
```

<a id="interface-CoderDone"></a>

**`CoderDone`** · `agents/contracts/coder-done.ts:80` · type · ×1 files · ×0 uses

```ts
export type CoderDone
```
