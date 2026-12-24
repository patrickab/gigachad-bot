# `packages/agent-factory/src/base/machine-usage.ts`

`runMeasured`, the one way to run a heavy command: the result of `runCommand`, and one `command` fact of what it cost.

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](control-group.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)

## Imported by

- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/core-sizes.ts`](../pool/core-sizes.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](../stats/insights-machine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`coresUsed`](#interface-coresUsed) | function | ×2 | ×2 | The cores a recorded command used on average, its CPU time over its run time; null when it was not measured. | `packages/agent-factory/src/base/machine-usage.ts:113-117` |
| [`MeasuredOptions`](#interface-MeasuredOptions) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-usage.ts:26-37` |
| [`commandName`](#interface-commandName) | function | ×1 | ×1 | The name a command without a `command` of its own is recorded under: its first words. Those after every leading `env… | `packages/agent-factory/src/base/machine-usage.ts:106-110` |
| [`runMeasured`](#interface-runMeasured) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-usage.ts:65-100` |

<a id="interface-coresUsed"></a>

**`coresUsed`** · `packages/agent-factory/src/base/machine-usage.ts:113-117` · function · ×2 files · ×2 uses

```ts
export function coresUsed({ usage, startedAt, endedAt }: Pick<CommandFact, "usage" | "startedAt" | "endedAt">): number | null
```

The cores a recorded command used on average, its CPU time over its run time; null when it was not measured.

<a id="interface-MeasuredOptions"></a>

**`MeasuredOptions`** · `packages/agent-factory/src/base/machine-usage.ts:26-37` · type · ×1 files · ×1 uses

```ts
export type MeasuredOptions
```

<a id="interface-commandName"></a>

**`commandName`** · `packages/agent-factory/src/base/machine-usage.ts:106-110` · function · ×1 files · ×1 uses

```ts
export function commandName(argv: readonly string[]): string
```

The name a command without a `command` of its own is recorded under: its first words.
Those after every leading `env NAME=value ...`, whose values can differ on every run.

<a id="interface-runMeasured"></a>

**`runMeasured`** · `packages/agent-factory/src/base/machine-usage.ts:65-100` · function · ×1 files · ×1 uses

```ts
export async function runMeasured(argv: string[], options: MeasuredOptions): Promise<CommandResult & { usage: MachineUsage }>
```
