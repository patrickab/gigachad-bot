# `packages/agent-factory/src/agents/explainer-queue.ts`

Decides which findings the next explainer run gets and records what its answer does to them.

Consumes:
- The findings logs of `memory-store/exploration`, which also words the request and reads the answer
- An agent and a clock handed in by its caller; the agent answers its report together with its typed answer

Provides:
- One run at a time per repository, resumable after its process died
- A run whose answer cannot be read counts as a failure on each of its findings; the queue asks the agent for no correction

State:
- `queue.json` in the explainer's folder: the run in progress, batching with cooldown, findings a clean-up run left unchecked

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/explainer-runner.ts`](explainer-runner.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](explainers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExplainerAgent`](#interface-ExplainerAgent) | interface | ×1 | ×1 | The agent of the runs, at the repository's checkout. | `packages/agent-factory/src/agents/explainer-queue.ts:51-57` |
| [`QueueRecord`](#interface-QueueRecord) | interface | ×1 | ×1 |  | `packages/agent-factory/src/agents/explainer-queue.ts:41-48` |
| [`readCleanUpWork`](#interface-readCleanUpWork) | function | ×1 | ×1 | What the clean-up requested for `repository` has not checked yet, without the findings it skips; null when none is… | `packages/agent-factory/src/agents/explainer-queue.ts:101-114` |
| [`readQueueRecord`](#interface-readQueueRecord) | function | ×1 | ×2 | The record in `dir`; an idle queue's when none was written yet. | `packages/agent-factory/src/agents/explainer-queue.ts:91-94` |
| [`runExplainerQueue`](#interface-runExplainerQueue) | function | ×1 | ×1 | Runs the queue until nothing waits, no clean-up is requested and no cooldown is left. | `packages/agent-factory/src/agents/explainer-queue.ts:127-153` |
| [`COOLDOWN_MS`](#interface-COOLDOWN_MS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/agents/explainer-queue.ts:28` |
| [`CleanUpWork`](#interface-CleanUpWork) | interface | ×0 | ×0 | A requested clean-up; `logs`: those with findings it has not checked yet, the reported ones first. | `packages/agent-factory/src/agents/explainer-queue.ts:77-80` |
| [`Clock`](#interface-Clock) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/explainer-queue.ts:59-62` |
| [`ExplainerQueue`](#interface-ExplainerQueue) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/explainer-queue.ts:64-71` |
| [`RunInProgress`](#interface-RunInProgress) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/explainer-queue.ts:34-39` |
| [`writeQueueRecord`](#interface-writeQueueRecord) | function | ×0 | ×0 |  | `packages/agent-factory/src/agents/explainer-queue.ts:96-98` |

<a id="interface-ExplainerAgent"></a>

**`ExplainerAgent`** · `packages/agent-factory/src/agents/explainer-queue.ts:51-57` · interface · ×1 files · ×1 uses

```ts
export interface ExplainerAgent
```

The agent of the runs, at the repository's checkout.

<a id="interface-QueueRecord"></a>

**`QueueRecord`** · `packages/agent-factory/src/agents/explainer-queue.ts:41-48` · interface · ×1 files · ×1 uses

```ts
export interface QueueRecord
```

<a id="interface-readCleanUpWork"></a>

**`readCleanUpWork`** · `packages/agent-factory/src/agents/explainer-queue.ts:101-114` · function · ×1 files · ×1 uses

```ts
export async function readCleanUpWork(repository: string, cleanUpMisses: QueueRecord["cleanUpMisses"]): Promise<CleanUpWork | null>
```

What the clean-up requested for `repository` has not checked yet, without the findings it skips; null when none is requested.

<a id="interface-readQueueRecord"></a>

**`readQueueRecord`** · `packages/agent-factory/src/agents/explainer-queue.ts:91-94` · function · ×1 files · ×2 uses

```ts
export async function readQueueRecord(dir: string): Promise<QueueRecord>
```

The record in `dir`; an idle queue's when none was written yet.

<a id="interface-runExplainerQueue"></a>

**`runExplainerQueue`** · `packages/agent-factory/src/agents/explainer-queue.ts:127-153` · function · ×1 files · ×1 uses

```ts
export async function runExplainerQueue(queue: ExplainerQueue): Promise<void>
```

Runs the queue until nothing waits, no clean-up is requested and no cooldown is left.

<a id="interface-COOLDOWN_MS"></a>

**`COOLDOWN_MS`** · `packages/agent-factory/src/agents/explainer-queue.ts:28` · constant · ×0 files · ×0 uses

```ts
export const COOLDOWN_MS
```

<a id="interface-CleanUpWork"></a>

**`CleanUpWork`** · `packages/agent-factory/src/agents/explainer-queue.ts:77-80` · interface · ×0 files · ×0 uses

```ts
export interface CleanUpWork
```

A requested clean-up; `logs`: those with findings it has not checked yet, the reported ones first.

<a id="interface-Clock"></a>

**`Clock`** · `packages/agent-factory/src/agents/explainer-queue.ts:59-62` · interface · ×0 files · ×0 uses

```ts
export interface Clock
```

<a id="interface-ExplainerQueue"></a>

**`ExplainerQueue`** · `packages/agent-factory/src/agents/explainer-queue.ts:64-71` · interface · ×0 files · ×0 uses

```ts
export interface ExplainerQueue
```

<a id="interface-RunInProgress"></a>

**`RunInProgress`** · `packages/agent-factory/src/agents/explainer-queue.ts:34-39` · interface · ×0 files · ×0 uses

```ts
export interface RunInProgress
```

<a id="interface-writeQueueRecord"></a>

**`writeQueueRecord`** · `packages/agent-factory/src/agents/explainer-queue.ts:96-98` · function · ×0 files · ×0 uses

```ts
export async function writeQueueRecord(dir: string, record: QueueRecord): Promise<void>
```
