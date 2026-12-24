# `packages/agent-factory/src/pool/core-sizes.ts`

How many cores a check or a probe books (contract core-budget, "Sizes"): what recent runs on this machine used.

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](../base/machine-usage.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pool/core-budget.ts`](core-budget.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordedSize`](#interface-recordedSize) | function | ×1 | ×1 | `sizeOf` by the kept figures of this machine. | `packages/agent-factory/src/pool/core-sizes.ts:58-60` |
| [`CoreFigure`](#interface-CoreFigure) | type | ×0 | ×0 | The cores recent runs of a command wanted, with `command` null those of all commands of the use. | `packages/agent-factory/src/pool/core-sizes.ts:21` |
| [`MIN_COMMAND_RUNS`](#interface-MIN_COMMAND_RUNS) | constant | ×0 | ×0 | With fewer measured runs neither a command nor a use has a figure of its own: one short run must not size the rest. | `packages/agent-factory/src/pool/core-sizes.ts:29` |
| [`RecordedUse`](#interface-RecordedUse) | type | ×0 | ×0 | The uses whose size follows the recorded runs. | `packages/agent-factory/src/pool/core-sizes.ts:18` |
| [`coreFiguresOf`](#interface-coreFiguresOf) | function | ×0 | ×0 | The figures `commands` show for `machine`: one per use and one per command, each with enough runs. | `packages/agent-factory/src/pool/core-sizes.ts:38-47` |
| [`sizeOf`](#interface-sizeOf) | function | ×0 | ×0 | The cores a run of `command` books: by its own figure, else its use's, else the default. | `packages/agent-factory/src/pool/core-sizes.ts:50-55` |

<a id="interface-recordedSize"></a>

**`recordedSize`** · `packages/agent-factory/src/pool/core-sizes.ts:58-60` · function · ×1 files · ×1 uses

```ts
export async function recordedSize(use: RecordedUse, command: string, suiteCores: number): Promise<number>
```

`sizeOf` by the kept figures of this machine.

<a id="interface-CoreFigure"></a>

**`CoreFigure`** · `packages/agent-factory/src/pool/core-sizes.ts:21` · type · ×0 files · ×0 uses

```ts
export type CoreFigure
```

The cores recent runs of a command wanted, with `command` null those of all commands of the use.

<a id="interface-MIN_COMMAND_RUNS"></a>

**`MIN_COMMAND_RUNS`** · `packages/agent-factory/src/pool/core-sizes.ts:29` · constant · ×0 files · ×0 uses

```ts
export const MIN_COMMAND_RUNS
```

With fewer measured runs neither a command nor a use has a figure of its own: one short run must not size the rest.

<a id="interface-RecordedUse"></a>

**`RecordedUse`** · `packages/agent-factory/src/pool/core-sizes.ts:18` · type · ×0 files · ×0 uses

```ts
export type RecordedUse
```

The uses whose size follows the recorded runs.

<a id="interface-coreFiguresOf"></a>

**`coreFiguresOf`** · `packages/agent-factory/src/pool/core-sizes.ts:38-47` · function · ×0 files · ×0 uses

```ts
export function coreFiguresOf(commands: readonly CommandFact[], machine: string): CoreFigure[]
```

The figures `commands` show for `machine`: one per use and one per command, each with enough runs.

<a id="interface-sizeOf"></a>

**`sizeOf`** · `packages/agent-factory/src/pool/core-sizes.ts:50-55` · function · ×0 files · ×0 uses

```ts
export function sizeOf(use: RecordedUse, command: string, figures: readonly CoreFigure[], suiteCores: number): number
```

The cores a run of `command` books: by its own figure, else its use's, else the default.
