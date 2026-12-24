# `packages/agent-factory/scripts/changed-tests.ts`

The test gate (`task_gates`, `merge_gates`): runs the test files repo-map says the change can affect (contract…

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/base/run.ts`](../src/base/run.ts.md)
- [`packages/agent-factory/src/release.ts`](../src/release.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../src/task/gates.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileResult`](#interface-FileResult) | interface | ×0 | ×0 | `leftProcess`: a process the file's run left behind still held its output when the run exited. | `packages/agent-factory/scripts/changed-tests.ts:68` |
| [`allTests`](#interface-allTests) | function | ×0 | ×0 |  | `packages/agent-factory/scripts/changed-tests.ts:40-42` |
| [`firstErrorLines`](#interface-firstErrorLines) | function | ×0 | ×0 | The first failure's opening lines in one file's `bun test` output, blank lines dropped; from the output's start when no… | `packages/agent-factory/scripts/changed-tests.ts:105-114` |
| [`gateMarks`](#interface-gateMarks) | function | ×0 | ×0 | The gate helper's trailer (`innerReruns`): the files that passed only alone (`flaky`) and those that failed alone too… | `packages/agent-factory/scripts/changed-tests.ts:117-119` |
| [`jobCount`](#interface-jobCount) | function | ×0 | ×0 | How many test files run at once: `FACTORY_TEST_JOBS`, else every core (a single test slot by default on small machines,… | `packages/agent-factory/scripts/changed-tests.ts:62-65` |
| [`runFiles`](#interface-runFiles) | function | ×0 | ×0 | Runs `files`, one `bun test` process per file, `jobs` at once and at low priority, the larger files first. A file that… | `packages/agent-factory/scripts/changed-tests.ts:76-102` |

<a id="interface-FileResult"></a>

**`FileResult`** · `packages/agent-factory/scripts/changed-tests.ts:68` · interface · ×0 files · ×0 uses

```ts
export interface FileResult
```

`leftProcess`: a process the file's run left behind still held its output when the run exited.

<a id="interface-allTests"></a>

**`allTests`** · `packages/agent-factory/scripts/changed-tests.ts:40-42` · function · ×0 files · ×0 uses

```ts
export function allTests(root: string): string[]
```

<a id="interface-firstErrorLines"></a>

**`firstErrorLines`** · `packages/agent-factory/scripts/changed-tests.ts:105-114` · function · ×0 files · ×0 uses

```ts
export function firstErrorLines(output: string): string[]
```

The first failure's opening lines in one file's `bun test` output, blank lines dropped; from the output's start when no failure is marked.

<a id="interface-gateMarks"></a>

**`gateMarks`** · `packages/agent-factory/scripts/changed-tests.ts:117-119` · function · ×0 files · ×0 uses

```ts
export function gateMarks(results: readonly FileResult[], flaky: readonly string[]): string | null
```

The gate helper's trailer (`innerReruns`): the files that passed only alone (`flaky`) and those that failed alone too (`reran`); null when none reran.

<a id="interface-jobCount"></a>

**`jobCount`** · `packages/agent-factory/scripts/changed-tests.ts:62-65` · function · ×0 files · ×0 uses

```ts
export function jobCount(env: Record<string, string | undefined>, cores: number): number
```

How many test files run at once: `FACTORY_TEST_JOBS`, else every core (a single test slot by default on small machines, the files run under `nice`).

<a id="interface-runFiles"></a>

**`runFiles`** · `packages/agent-factory/scripts/changed-tests.ts:76-102` · function · ×0 files · ×0 uses

```ts
export async function runFiles(root: string, files: string[], jobs: number): Promise<{ results: FileResult[]; flaky: string[] }>
```

Runs `files`, one `bun test` process per file, `jobs` at once and at low priority, the larger files first.
A file that fails is run once more alone after the others: passing then, it passes and is named flaky (a test that
only fails beside others is a timing problem, not a broken change).
A file's run ends when its `bun test` exits, not when a process it left behind lets go of the output.
