# `packages/agent-factory/src/base/machine-usage.ts`

Runs a heavy command such as a test run and records how much CPU time and memory it used

The factory shares a machine's cores among many agents and needs to know what their commands really cost. Each command runs in a systemd scope, a control group of its own, optionally with a limit on its cores, while its result stays that of a plain run.

Consumes:
- A systemd user manager and `systemd-run`; without them the command runs plainly and unmeasured
- The calling process's `PI_SESSION_ID`, to find the agent the cost belongs to when no subject is given

Provides:
- The command's result with its usage and whether the core limit held, and one `command` fact, also when running it threw
- The name commands are grouped by and the average cores a recorded one used

Invariants:
- Exit code, signals and process group are those of a plain run: `env`, `systemd-run` and the wrapper shell all exec
- A holder process keeps the group alive until its figures are read; it is counted out of the process peak
- Callers do not use it inside a command that is measured already

Facts:
- `systemd-run` needs `XDG_RUNTIME_DIR`: where the command's environment has it unset or empty, it is set for `systemd-run` and the wrapper makes it unset or empty again before the command
- systemd sets `INVOCATION_ID` for a command in a scope
- What the command left running gets 5 s to end, then the kernel kills it; without a scope it stays
- That grace delays the answer but is in neither the figures nor the recorded end
- A scope that did not start is told by the missing mark of the wrapper: only then does the command run again plainly
- A core limit holds only where the group has the kernel's CPU controller; `limited` of the result and the fact tells
- A custom `exec` that ignores `spawnAs` leaves the command unmeasured
- Work handed to a service manager or container daemon runs outside the group, unseen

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
| [`coresUsed`](#interface-coresUsed) | function | ×2 | ×2 | The cores a recorded command used on average, its CPU time over its run time; null when it was not measured. | `packages/agent-factory/src/base/machine-usage.ts:118-122` |
| [`MeasuredOptions`](#interface-MeasuredOptions) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-usage.ts:28-39` |
| [`MeasuredResult`](#interface-MeasuredResult) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-usage.ts:43` |
| [`commandName`](#interface-commandName) | function | ×1 | ×1 | The name a command without a `command` of its own is recorded under: its first words. Those after every leading `env… | `packages/agent-factory/src/base/machine-usage.ts:111-115` |
| [`runMeasured`](#interface-runMeasured) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-usage.ts:69-105` |

<a id="interface-coresUsed"></a>

**`coresUsed`** · `packages/agent-factory/src/base/machine-usage.ts:118-122` · function · ×2 files · ×2 uses

```ts
export function coresUsed({ usage, startedAt, endedAt }: Pick<CommandFact, "usage" | "startedAt" | "endedAt">): number | null
```

The cores a recorded command used on average, its CPU time over its run time; null when it was not measured.

<a id="interface-MeasuredOptions"></a>

**`MeasuredOptions`** · `packages/agent-factory/src/base/machine-usage.ts:28-39` · type · ×1 files · ×1 uses

```ts
export type MeasuredOptions
```

<a id="interface-MeasuredResult"></a>

**`MeasuredResult`** · `packages/agent-factory/src/base/machine-usage.ts:43` · type · ×1 files · ×1 uses

```ts
export type MeasuredResult
```

<a id="interface-commandName"></a>

**`commandName`** · `packages/agent-factory/src/base/machine-usage.ts:111-115` · function · ×1 files · ×1 uses

```ts
export function commandName(argv: readonly string[]): string
```

The name a command without a `command` of its own is recorded under: its first words.
Those after every leading `env NAME=value ...`, whose values can differ on every run.

<a id="interface-runMeasured"></a>

**`runMeasured`** · `packages/agent-factory/src/base/machine-usage.ts:69-105` · function · ×1 files · ×1 uses

```ts
export async function runMeasured(argv: string[], options: MeasuredOptions): Promise<MeasuredResult>
```
