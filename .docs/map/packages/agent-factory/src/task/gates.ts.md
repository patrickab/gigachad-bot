# `packages/agent-factory/src/task/gates.ts`

Runs a repository's gate commands (checks such as tests and lint) on a worktree and decides pass, flaky or fail.

The factory's gate runs go through here: a task's rounds, the merge, a wave's suite, a workspace's landing and the proof that a branch passes its merge gates. Commands run in order up to the first failure, and a failed one runs a second time, so a flaky test does not block work but is recorded.

Consumes:
- The machine's core budget: each run of a step waits for its cores there, runs limited to them and is measured; the budget alone decides whether a run inside a booked command books
- Two optional lines in a step's output: `factory-tests: ...` for the tests it selected, read in a task gate run only, and a last line `gate-reruns: {...}` for tests it reran itself
- The pi-slot folder's package refresh before the first step, so a lockfile changed since the folder was prepared does not meet old `node_modules`; any other folder, or a machine without `agent-subvol`, gets no refresh

Provides:
- A verdict `passed`, `flaky`, `failed` or `infra`, with each step's output tail and the failing step's whole output
- `FACTORY_BASE` and `FACTORY_CHANGED` for each step of a task gate run, and `FACTORY_OWN_TESTS=1` when a wave task's merge asks for its own tests only
- One gate fact per run with a step: the wait for the first step's cores, step times and exits, test counts, flaky names
- One command fact per booked run of a step, a rerun included: `check` for a step of `gatesQueue`, else `suite` for a landing, plan or proof and `probe` for a task's round or merge
- A command fact's name is the step's command, with `FACTORY_OWN_TESTS=1 ` before it when the run got that variable: the core budget sizes both kinds apart

Invariants:
- The exit code alone decides whether a step passed; selection lines and test counts never change it
- No second run after the infra exit code, a kill, a timeout, a stop, or when the step says it reran tests itself
- A failing command is a verdict; what throws is an empty root, a git failure of its own, a failed package refresh or an error of the core budget, such as an invalid `machine.yaml` or its lock staying busy for a minute
- A stop while a step waits for its cores ends the gate as failed, with that run of the step killed and never started
- `gatesQueue` is compared with the step's argv, not its recorded name, so a check stays a check with own tests

Facts:
- The gate fact's step names and the flaky fallback name are the plain command, also with own tests
- The gate fact's `startedAt` is when the first step got its cores; inside a booked command, where nothing is booked, when its command started
- A gate run stopped while its first step waited records its end as `startedAt`, so its whole time reads as wait
- A failure to compute the change variables is swallowed: the step runs without them, own tests included, and is recorded as the full run it then is
- The change variables are computed before each run of a step, before its wait for cores
- The rerun trailer counts only as the very last output line: anything printed after it hides it
- Failing test names come from output patterns of bun, jest, vitest, go and pytest, test counts from those of all but go; an unknown runner's flaky step is recorded under its command
- With `clean` set, untracked files are deleted from the worktree after the steps: the caller must have checked it was clean
- Test counts are read from the stored output tail, not the whole output
- A step measured in a systemd scope cannot leave a daemon behind in it: what it left running is killed after 5 s; without a user manager, or when a service manager or container daemon runs it, it stays

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/central/land.ts`](../central/land.ts.md)
- [`packages/agent-factory/src/central/proof.ts`](../central/proof.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](after-merge.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](land-hook.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](upstream.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runGates`](#interface-runGates) | function | ×6 | ×6 | Runs the gates of `list` on `tree` up to the first failing one; a run with a step leaves its gate fact. | `packages/agent-factory/src/task/gates.ts:213-223` |
| [`GateStep`](#interface-GateStep) | interface | ×4 | ×9 |  | `packages/agent-factory/src/task/gates.ts:33-45` |
| [`GateRecord`](#interface-GateRecord) | type | ×3 | ×4 | Whose gate run it is, as its gate fact names it (contract run-facts). With `merges` (a batch) `kind` stays that of the… | `packages/agent-factory/src/task/gates.ts:87` |
| [`TestSelection`](#interface-TestSelection) | type | ×3 | ×3 | What a step said it ran: `selected` of `total` test files, or every test for `all`, the reason. | `packages/agent-factory/src/task/gates.ts:48` |
| [`blockingGates`](#interface-blockingGates) | function | ×3 | ×3 | The gates of a lone task's merge: `task_gates` alone where the repository keeps `gates` out of it and has any. | `packages/agent-factory/src/task/gates.ts:226-229` |
| [`selectionText`](#interface-selectionText) | function | ×3 | ×3 | A selection for reading: `12/103` or `all: &lt;reason>`. | `packages/agent-factory/src/task/gates.ts:72-74` |
| [`failingTests`](#interface-failingTests) | function | ×2 | ×2 | The failing test names in a run's output, at most `MAX_NAMES`, in order and without repeats. | `packages/agent-factory/src/task/gates.ts:145-156` |
| [`gateStepPassed`](#interface-gateStepPassed) | function | ×2 | ×4 | Whether a gate step passed: exit 0, not killed. | `packages/agent-factory/src/task/gates.ts:252-254` |
| [`GateRun`](#interface-GateRun) | interface | ×1 | ×5 |  | `packages/agent-factory/src/task/gates.ts:76-81` |
| [`GateTree`](#interface-GateTree) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/gates.ts:89-105` |
| [`gateStep`](#interface-gateStep) | function | ×1 | ×2 | A command's result as a gate step (`flaky` null: it did not pass on a rerun). | `packages/agent-factory/src/task/gates.ts:257-261` |
| [`innerReruns`](#interface-innerReruns) | function | ×1 | ×1 | What the output's last line, its trailer (`rerunsTrailer`), says the step reran: `flaky` (passed then), `failing`… | `packages/agent-factory/src/task/gates.ts:119-133` |
| [`GateVerdict`](#interface-GateVerdict) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/gates.ts:31` |
| [`RERUNS_MARK`](#interface-RERUNS_MARK) | constant | ×0 | ×0 | The trailer `gate-reruns: {"flaky": [...], "reran": [...]}`: names the step reran itself, passing then (`flaky`) or… | `packages/agent-factory/src/task/gates.ts:108` |
| [`rerunsTrailer`](#interface-rerunsTrailer) | function | ×0 | ×0 | The trailer line of a step that reran `flaky` (passed then) and `reran` (failed again) itself; null when it reran… | `packages/agent-factory/src/task/gates.ts:111-113` |
| [`testCounts`](#interface-testCounts) | function | ×0 | ×0 | The tests the last summary line of `output` counts; null without one. | `packages/agent-factory/src/task/gates.ts:166-181` |
| [`testSelection`](#interface-testSelection) | function | ×0 | ×0 | The last valid selection line of `output`; null without one. | `packages/agent-factory/src/task/gates.ts:54-69` |

<a id="interface-runGates"></a>

**`runGates`** · `packages/agent-factory/src/task/gates.ts:213-223` · function · ×6 files · ×6 uses

```ts
export async function runGates(list: readonly string[][], tree: GateTree): Promise<GateRun>
```

Runs the gates of `list` on `tree` up to the first failing one; a run with a step leaves its gate fact.

<a id="interface-GateStep"></a>

**`GateStep`** · `packages/agent-factory/src/task/gates.ts:33-45` · interface · ×4 files · ×9 uses

```ts
export interface GateStep
```

<a id="interface-GateRecord"></a>

**`GateRecord`** · `packages/agent-factory/src/task/gates.ts:87` · type · ×3 files · ×4 uses

```ts
export type GateRecord
```

Whose gate run it is, as its gate fact names it (contract run-facts). With `merges` (a batch) `kind` stays that of
the merge running it, which decides the cores it books; the fact says `merge_batch`.

<a id="interface-TestSelection"></a>

**`TestSelection`** · `packages/agent-factory/src/task/gates.ts:48` · type · ×3 files · ×3 uses

```ts
export type TestSelection
```

What a step said it ran: `selected` of `total` test files, or every test for `all`, the reason.

<a id="interface-blockingGates"></a>

**`blockingGates`** · `packages/agent-factory/src/task/gates.ts:226-229` · function · ×3 files · ×3 uses

```ts
export function blockingGates(config: FactoryConfig): string[][]
```

The gates of a lone task's merge: `task_gates` alone where the repository keeps `gates` out of it and has any.

<a id="interface-selectionText"></a>

**`selectionText`** · `packages/agent-factory/src/task/gates.ts:72-74` · function · ×3 files · ×3 uses

```ts
export function selectionText(selection: TestSelection): string
```

A selection for reading: `12/103` or `all: <reason>`.

<a id="interface-failingTests"></a>

**`failingTests`** · `packages/agent-factory/src/task/gates.ts:145-156` · function · ×2 files · ×2 uses

```ts
export function failingTests(output: string): string[]
```

The failing test names in a run's output, at most `MAX_NAMES`, in order and without repeats.

<a id="interface-gateStepPassed"></a>

**`gateStepPassed`** · `packages/agent-factory/src/task/gates.ts:252-254` · function · ×2 files · ×4 uses

```ts
export function gateStepPassed(step: GateStep): boolean
```

Whether a gate step passed: exit 0, not killed.

<a id="interface-GateRun"></a>

**`GateRun`** · `packages/agent-factory/src/task/gates.ts:76-81` · interface · ×1 files · ×5 uses

```ts
export interface GateRun
```

<a id="interface-GateTree"></a>

**`GateTree`** · `packages/agent-factory/src/task/gates.ts:89-105` · interface · ×1 files · ×1 uses

```ts
export interface GateTree
```

<a id="interface-gateStep"></a>

**`gateStep`** · `packages/agent-factory/src/task/gates.ts:257-261` · function · ×1 files · ×2 uses

```ts
export function gateStep(argv: string[], result: CommandResult, flaky: string[] | null = null): GateStep
```

A command's result as a gate step (`flaky` null: it did not pass on a rerun).

<a id="interface-innerReruns"></a>

**`innerReruns`** · `packages/agent-factory/src/task/gates.ts:119-133` · function · ×1 files · ×1 uses

```ts
export function innerReruns(output: string): { flaky: string[]; failing: string[]; reran: boolean }
```

What the output's last line, its trailer (`rerunsTrailer`), says the step reran: `flaky` (passed then), `failing`
(failed again), `reran` whether it reran anything.

<a id="interface-GateVerdict"></a>

**`GateVerdict`** · `packages/agent-factory/src/task/gates.ts:31` · type · ×0 files · ×0 uses

```ts
export type GateVerdict
```

<a id="interface-RERUNS_MARK"></a>

**`RERUNS_MARK`** · `packages/agent-factory/src/task/gates.ts:108` · constant · ×0 files · ×0 uses

```ts
export const RERUNS_MARK
```

The trailer `gate-reruns: {"flaky": [...], "reran": [...]}`: names the step reran itself, passing then (`flaky`) or failing again (`reran`).

<a id="interface-rerunsTrailer"></a>

**`rerunsTrailer`** · `packages/agent-factory/src/task/gates.ts:111-113` · function · ×0 files · ×0 uses

```ts
export function rerunsTrailer(flaky: readonly string[], reran: readonly string[]): string | null
```

The trailer line of a step that reran `flaky` (passed then) and `reran` (failed again) itself; null when it reran nothing.

<a id="interface-testCounts"></a>

**`testCounts`** · `packages/agent-factory/src/task/gates.ts:166-181` · function · ×0 files · ×0 uses

```ts
export function testCounts(output: string): { run: number; failed: number } | null
```

The tests the last summary line of `output` counts; null without one.

<a id="interface-testSelection"></a>

**`testSelection`** · `packages/agent-factory/src/task/gates.ts:54-69` · function · ×0 files · ×0 uses

```ts
export function testSelection(output: string): TestSelection | null
```

The last valid selection line of `output`; null without one.
