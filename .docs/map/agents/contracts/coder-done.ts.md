# `agents/contracts/coder-done.ts`

Defines the report a coder or documenter agent hands over when its work ends or is stopped.

The wave's orchestrator, the factory's code and the next reviewer read it to learn what was done and what is left.

Consumes:
- The shared finding answer shape

Provides:
- The `coder_done` hand-over: `done` and `open_points` are required; findings, answers, deviations, unverified points and unfinished files are optional

Facts:
- A non-empty `open_points` wakes the orchestrator, as its description tells the agent
- The schema keeps `unfinished` optional, although its description requires it after a stop at the output limit
- A finding left out of `findings` counts as open

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)
- [`agents/contracts/shapes.ts`](shapes.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CODER_DONE`](#interface-CODER_DONE) | constant | ×1 | ×2 |  | `agents/contracts/coder-done.ts:63-67` |
| [`CoderDone`](#interface-CoderDone) | type | ×1 | ×0 |  | `agents/contracts/coder-done.ts:61` |

<a id="interface-CODER_DONE"></a>

**`CODER_DONE`** · `agents/contracts/coder-done.ts:63-67` · constant · ×1 files · ×2 uses

```ts
export const CODER_DONE: AgentContract<CoderDone>
```

<a id="interface-CoderDone"></a>

**`CoderDone`** · `agents/contracts/coder-done.ts:61` · type · ×1 files · ×0 uses

```ts
export type CoderDone
```
