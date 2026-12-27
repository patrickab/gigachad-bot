# `packages/agent-factory/src/task/gate-progress.ts`

How far the gates of a landing are, while they run (contract gate-progress).

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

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
| [`GateTracker`](#interface-GateTracker) | interface | ×2 | ×3 |  | `packages/agent-factory/src/task/gate-progress.ts:131-138` |
| [`trackGates`](#interface-trackGates) | function | ×2 | ×2 | Publishes the progress of `gates`, all the gates the landing or proof `id` runs. | `packages/agent-factory/src/task/gate-progress.ts:141-170` |
| [`StepProgress`](#interface-StepProgress) | interface | ×1 | ×1 | Where one gate run stands: `finished` of its list are done, the next one runs since `startedAt` (null: it waits for… | `packages/agent-factory/src/task/gate-progress.ts:36-40` |
| [`TestProgress`](#interface-TestProgress) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/gate-progress.ts:28-33` |
| [`withTestProgress`](#interface-withTestProgress) | function | ×1 | ×1 | Runs one gate and tells `onTests` whenever its progress changed; `run` gets what the gate's command needs for it. | `packages/agent-factory/src/task/gate-progress.ts:96-129` |
| [`GateProgress`](#interface-GateProgress) | interface | ×0 | ×0 | The published state of all the gates of one landing or proof. | `packages/agent-factory/src/task/gate-progress.ts:43-52` |
| [`pytestProgress`](#interface-pytestProgress) | function | ×0 | ×0 | Reads pytest's progress from output that comes in pieces: each call answers where it stands after `chunk`. | `packages/agent-factory/src/task/gate-progress.ts:66-93` |
| [`readGateProgress`](#interface-readGateProgress) | function | ×0 | ×0 | The published progress of `id`; null when none is kept. | `packages/agent-factory/src/task/gate-progress.ts:194-197` |
| [`reportedProgress`](#interface-reportedProgress) | function | ×0 | ×0 | The progress a gate wrote into its file; null for anything but a valid line. | `packages/agent-factory/src/task/gate-progress.ts:58-63` |

<a id="interface-GateTracker"></a>

**`GateTracker`** · `packages/agent-factory/src/task/gate-progress.ts:131-138` · interface · ×2 files · ×3 uses

```ts
export interface GateTracker
```

<a id="interface-trackGates"></a>

**`trackGates`** · `packages/agent-factory/src/task/gate-progress.ts:141-170` · function · ×2 files · ×2 uses

```ts
export async function trackGates(id: string, gates: readonly string[][]): Promise<GateTracker>
```

Publishes the progress of `gates`, all the gates the landing or proof `id` runs.

<a id="interface-StepProgress"></a>

**`StepProgress`** · `packages/agent-factory/src/task/gate-progress.ts:36-40` · interface · ×1 files · ×1 uses

```ts
export interface StepProgress
```

Where one gate run stands: `finished` of its list are done, the next one runs since `startedAt` (null: it waits for cores, or none is left).

<a id="interface-TestProgress"></a>

**`TestProgress`** · `packages/agent-factory/src/task/gate-progress.ts:28-33` · interface · ×1 files · ×2 uses

```ts
export interface TestProgress
```

<a id="interface-withTestProgress"></a>

**`withTestProgress`** · `packages/agent-factory/src/task/gate-progress.ts:96-129` · function · ×1 files · ×1 uses

```ts
export async function withTestProgress<T>(onTests: (tests: TestProgress) => void, run: (watch: { env: Record<string, string>; onOutput: (chunk: string) => void }) => Promise<T>): Promise<T>
```

Runs one gate and tells `onTests` whenever its progress changed; `run` gets what the gate's command needs for it.

<a id="interface-GateProgress"></a>

**`GateProgress`** · `packages/agent-factory/src/task/gate-progress.ts:43-52` · interface · ×0 files · ×0 uses

```ts
export interface GateProgress extends StepProgress
```

The published state of all the gates of one landing or proof.

<a id="interface-pytestProgress"></a>

**`pytestProgress`** · `packages/agent-factory/src/task/gate-progress.ts:66-93` · function · ×0 files · ×0 uses

```ts
export function pytestProgress(): (chunk: string) => TestProgress | null
```

Reads pytest's progress from output that comes in pieces: each call answers where it stands after `chunk`.

<a id="interface-readGateProgress"></a>

**`readGateProgress`** · `packages/agent-factory/src/task/gate-progress.ts:194-197` · function · ×0 files · ×0 uses

```ts
export async function readGateProgress(id: string): Promise<GateProgress | null>
```

The published progress of `id`; null when none is kept.

<a id="interface-reportedProgress"></a>

**`reportedProgress`** · `packages/agent-factory/src/task/gate-progress.ts:58-63` · function · ×0 files · ×0 uses

```ts
export function reportedProgress(text: string): TestProgress | null
```

The progress a gate wrote into its file; null for anything but a valid line.
