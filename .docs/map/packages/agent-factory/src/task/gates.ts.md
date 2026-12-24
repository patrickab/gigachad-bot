# `packages/agent-factory/src/task/gates.ts`

The one gate runner (contract gate-runner): `runGates` runs a list of gate commands on a tree, in order, up to the…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/test-slots.ts`](../pool/test-slots.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/scripts/changed-tests.ts`](../../scripts/changed-tests.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runGates`](#interface-runGates) | function | ×5 | ×5 | Runs the gates of `list` on `tree` up to the first failing one; a run with a step leaves its gate fact. | `packages/agent-factory/src/task/gates.ts:203-213` |
| [`GateStep`](#interface-GateStep) | interface | ×4 | ×10 |  | `packages/agent-factory/src/task/gates.ts:29-41` |
| [`TestSelection`](#interface-TestSelection) | type | ×3 | ×3 | What a step said it ran: `selected` of `total` test files, or every test for `all`, the reason. | `packages/agent-factory/src/task/gates.ts:44` |
| [`selectionText`](#interface-selectionText) | function | ×3 | ×3 | A selection for reading: `12/103` or `all: &lt;reason>`. | `packages/agent-factory/src/task/gates.ts:68-70` |
| [`GateRecord`](#interface-GateRecord) | type | ×2 | ×3 | Whose gate run it is, as its gate fact names it (contract run-facts). | `packages/agent-factory/src/task/gates.ts:80` |
| [`failingTests`](#interface-failingTests) | function | ×2 | ×2 | The failing test names in a run's output, at most `MAX_NAMES`, in order and without repeats. | `packages/agent-factory/src/task/gates.ts:135-146` |
| [`GateRun`](#interface-GateRun) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/gates.ts:72-77` |
| [`GateTree`](#interface-GateTree) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/gates.ts:82-98` |
| [`gateStep`](#interface-gateStep) | function | ×1 | ×1 | A command's result as a gate step (`flaky` null: it did not pass on a rerun). | `packages/agent-factory/src/task/gates.ts:236-240` |
| [`innerReruns`](#interface-innerReruns) | function | ×1 | ×1 | What the output's last line, its trailer (`rerunsTrailer`), says the step reran: `flaky` (passed then), `failing`… | `packages/agent-factory/src/task/gates.ts:112-126` |
| [`rerunsTrailer`](#interface-rerunsTrailer) | function | ×1 | ×1 | The trailer line of a step that reran `flaky` (passed then) and `reran` (failed again) itself; null when it reran… | `packages/agent-factory/src/task/gates.ts:104-106` |
| [`GateVerdict`](#interface-GateVerdict) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/gates.ts:27` |
| [`RERUNS_MARK`](#interface-RERUNS_MARK) | constant | ×0 | ×0 | The trailer `gate-reruns: {"flaky": [...], "reran": [...]}`: names the step reran itself, passing then (`flaky`) or… | `packages/agent-factory/src/task/gates.ts:101` |
| [`testCounts`](#interface-testCounts) | function | ×0 | ×0 | The tests the last summary line of `output` counts; null without one. | `packages/agent-factory/src/task/gates.ts:156-171` |
| [`testSelection`](#interface-testSelection) | function | ×0 | ×0 | The last valid selection line of `output`; null without one. | `packages/agent-factory/src/task/gates.ts:50-65` |

<a id="interface-runGates"></a>

**`runGates`** · `packages/agent-factory/src/task/gates.ts:203-213` · function · ×5 files · ×5 uses

```ts
export async function runGates(list: readonly string[][], tree: GateTree): Promise<GateRun>
```

Runs the gates of `list` on `tree` up to the first failing one; a run with a step leaves its gate fact.

<a id="interface-GateStep"></a>

**`GateStep`** · `packages/agent-factory/src/task/gates.ts:29-41` · interface · ×4 files · ×10 uses

```ts
export interface GateStep
```

<a id="interface-TestSelection"></a>

**`TestSelection`** · `packages/agent-factory/src/task/gates.ts:44` · type · ×3 files · ×3 uses

```ts
export type TestSelection
```

What a step said it ran: `selected` of `total` test files, or every test for `all`, the reason.

<a id="interface-selectionText"></a>

**`selectionText`** · `packages/agent-factory/src/task/gates.ts:68-70` · function · ×3 files · ×3 uses

```ts
export function selectionText(selection: TestSelection): string
```

A selection for reading: `12/103` or `all: <reason>`.

<a id="interface-GateRecord"></a>

**`GateRecord`** · `packages/agent-factory/src/task/gates.ts:80` · type · ×2 files · ×3 uses

```ts
export type GateRecord
```

Whose gate run it is, as its gate fact names it (contract run-facts).

<a id="interface-failingTests"></a>

**`failingTests`** · `packages/agent-factory/src/task/gates.ts:135-146` · function · ×2 files · ×2 uses

```ts
export function failingTests(output: string): string[]
```

The failing test names in a run's output, at most `MAX_NAMES`, in order and without repeats.

<a id="interface-GateRun"></a>

**`GateRun`** · `packages/agent-factory/src/task/gates.ts:72-77` · interface · ×1 files · ×2 uses

```ts
export interface GateRun
```

<a id="interface-GateTree"></a>

**`GateTree`** · `packages/agent-factory/src/task/gates.ts:82-98` · interface · ×1 files · ×1 uses

```ts
export interface GateTree
```

<a id="interface-gateStep"></a>

**`gateStep`** · `packages/agent-factory/src/task/gates.ts:236-240` · function · ×1 files · ×1 uses

```ts
export function gateStep(argv: string[], result: CommandResult, flaky: string[] | null = null): GateStep
```

A command's result as a gate step (`flaky` null: it did not pass on a rerun).

<a id="interface-innerReruns"></a>

**`innerReruns`** · `packages/agent-factory/src/task/gates.ts:112-126` · function · ×1 files · ×1 uses

```ts
export function innerReruns(output: string): { flaky: string[]; failing: string[]; reran: boolean }
```

What the output's last line, its trailer (`rerunsTrailer`), says the step reran: `flaky` (passed then), `failing`
(failed again), `reran` whether it reran anything.

<a id="interface-rerunsTrailer"></a>

**`rerunsTrailer`** · `packages/agent-factory/src/task/gates.ts:104-106` · function · ×1 files · ×1 uses

```ts
export function rerunsTrailer(flaky: readonly string[], reran: readonly string[]): string | null
```

The trailer line of a step that reran `flaky` (passed then) and `reran` (failed again) itself; null when it reran nothing.

<a id="interface-GateVerdict"></a>

**`GateVerdict`** · `packages/agent-factory/src/task/gates.ts:27` · type · ×0 files · ×0 uses

```ts
export type GateVerdict
```

<a id="interface-RERUNS_MARK"></a>

**`RERUNS_MARK`** · `packages/agent-factory/src/task/gates.ts:101` · constant · ×0 files · ×0 uses

```ts
export const RERUNS_MARK
```

The trailer `gate-reruns: {"flaky": [...], "reran": [...]}`: names the step reran itself, passing then (`flaky`) or failing again (`reran`).

<a id="interface-testCounts"></a>

**`testCounts`** · `packages/agent-factory/src/task/gates.ts:156-171` · function · ×0 files · ×0 uses

```ts
export function testCounts(output: string): { run: number; failed: number } | null
```

The tests the last summary line of `output` counts; null without one.

<a id="interface-testSelection"></a>

**`testSelection`** · `packages/agent-factory/src/task/gates.ts:50-65` · function · ×0 files · ×0 uses

```ts
export function testSelection(output: string): TestSelection | null
```

The last valid selection line of `output`; null without one.
