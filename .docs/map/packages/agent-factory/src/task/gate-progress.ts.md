# `packages/agent-factory/src/task/gate-progress.ts`

Publishes how far the checks (gates) of a running landing are, so a user can see progress and estimate the rest.

A gate reports its tests through a file or through pytest's own progress output; each gate also has its usual run time from recent passed runs.

Consumes:
- The file a gate writes, named by `FACTORY_PROGRESS`, as `<done>/<total>[ <unit>]`
- Pytest output, and the recently recorded commands of the run facts

Provides:
- A run wrapper that reports a gate's test progress, and a tracker that keeps the state of all gates of one landing or proof

Invariants:
- Best effort: a failure here fails no gate and no landing

State:
- `<factory home>/gate-progress/<id>.json`, rewritten on each change and removed at the end; gigachad-bot reads it directly

Facts:
- The state file does not tell whether the run still lives: read it only while the workspace lands or its full run runs
- Once a gate wrote a valid progress file, its output no longer counts
- Output progress is not shown before pytest's first share, so the usual time stands instead of a lasting 0
- State files unchanged for 7 days are removed as left by killed runs
- The usual time is the median of a command's last 5 passed runs within 14 days

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GateTracker`](#interface-GateTracker) | interface | ×2 | ×3 |  | `packages/agent-factory/src/task/gate-progress.ts:115-122` |
| [`trackGates`](#interface-trackGates) | function | ×2 | ×2 | Publishes the progress of `gates`, all the gates the landing or proof `id` runs. | `packages/agent-factory/src/task/gate-progress.ts:125-154` |
| [`StepProgress`](#interface-StepProgress) | type | ×1 | ×1 | Where one gate run stands: `finished` of its list are done, the next one runs since `startedAt`. | `packages/agent-factory/src/task/gate-progress.ts:36` |
| [`TestProgress`](#interface-TestProgress) | type | ×1 | ×2 |  | `packages/agent-factory/src/task/gate-progress.ts:30` |
| [`withTestProgress`](#interface-withTestProgress) | function | ×1 | ×1 | Runs one gate and tells `onTests` whenever its progress changed; `run` gets what the gate's command needs for it. | `packages/agent-factory/src/task/gate-progress.ts:80-113` |
| [`GateProgress`](#interface-GateProgress) | type | ×0 | ×0 | The published state of all the gates of one landing or proof. | `packages/agent-factory/src/task/gate-progress.ts:33` |
| [`pytestProgress`](#interface-pytestProgress) | function | ×0 | ×0 | Reads pytest's progress from output that comes in pieces: each call answers where it stands after `chunk`. | `packages/agent-factory/src/task/gate-progress.ts:50-77` |
| [`reportedProgress`](#interface-reportedProgress) | function | ×0 | ×0 | The progress a gate wrote into its file; null for anything but a valid line. | `packages/agent-factory/src/task/gate-progress.ts:42-47` |

<a id="interface-GateTracker"></a>

**`GateTracker`** · `packages/agent-factory/src/task/gate-progress.ts:115-122` · interface · ×2 files · ×3 uses

```ts
export interface GateTracker
```

<a id="interface-trackGates"></a>

**`trackGates`** · `packages/agent-factory/src/task/gate-progress.ts:125-154` · function · ×2 files · ×2 uses

```ts
export async function trackGates(id: string, gates: readonly string[][]): Promise<GateTracker>
```

Publishes the progress of `gates`, all the gates the landing or proof `id` runs.

<a id="interface-StepProgress"></a>

**`StepProgress`** · `packages/agent-factory/src/task/gate-progress.ts:36` · type · ×1 files · ×1 uses

```ts
export type StepProgress
```

Where one gate run stands: `finished` of its list are done, the next one runs since `startedAt`.

<a id="interface-TestProgress"></a>

**`TestProgress`** · `packages/agent-factory/src/task/gate-progress.ts:30` · type · ×1 files · ×2 uses

```ts
export type TestProgress
```

<a id="interface-withTestProgress"></a>

**`withTestProgress`** · `packages/agent-factory/src/task/gate-progress.ts:80-113` · function · ×1 files · ×1 uses

```ts
export async function withTestProgress<T>(onTests: (tests: TestProgress) => void, run: (watch: { env: Record<string, string>; onOutput: (chunk: string) => void }) => Promise<T>): Promise<T>
```

Runs one gate and tells `onTests` whenever its progress changed; `run` gets what the gate's command needs for it.

<a id="interface-GateProgress"></a>

**`GateProgress`** · `packages/agent-factory/src/task/gate-progress.ts:33` · type · ×0 files · ×0 uses

```ts
export type GateProgress
```

The published state of all the gates of one landing or proof.

<a id="interface-pytestProgress"></a>

**`pytestProgress`** · `packages/agent-factory/src/task/gate-progress.ts:50-77` · function · ×0 files · ×0 uses

```ts
export function pytestProgress(): (chunk: string) => TestProgress | null
```

Reads pytest's progress from output that comes in pieces: each call answers where it stands after `chunk`.

<a id="interface-reportedProgress"></a>

**`reportedProgress`** · `packages/agent-factory/src/task/gate-progress.ts:42-47` · function · ×0 files · ×0 uses

```ts
export function reportedProgress(text: string): TestProgress | null
```

The progress a gate wrote into its file; null for anything but a valid line.
