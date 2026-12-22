# `src/t3/checkpoints.ts`

Lists, rewinds to, forks from and diffs checkpoints on the t3 fork; shares its rollback with turn removal.

Only checkpoints of completed runs with status ready, a run id and an appRunOrdinal are listed, so the fork's baseline record (runId null, ordinal 0) is not offered as a rewind target. removeTurn.ts reads the full captured projection (baseline included) and rolls back through the same rollback function as rewind.

Consumes:
- orchestration.getThreadProjection (runs, checkpoints)
- orchestration.dispatchCommand checkpoint.rollback and thread.fork
- orchestration.getTurnDiff
- Thread events checkpoint.rollback-requested, provider-thread.updated, thread.metadata-updated (rollbackFailure {requestId, message})

Provides:
- checkpoints, rewind, fork, diff, splitUnifiedPatch
- rollbackTo and capturedCheckpointProjection for removeTurn.ts
- CAPABILITIES: checkpoints, fileRestore, fork, diffs (on every bare harness)

Invariants:
- rollbackTo sends restoreFiles as given; false rewinds the conversation only (rewind defaults it to true)
- rollbackTo subscribes before dispatching and resolves on the provider-thread.updated that follows checkpoint.rollback-requested; a rollbackFailure for its command id rejects unavailable
- Listing and capturedCheckpointProjection wait until every completed run names its checkpoint
- fork PUTs the source's agent definition for the new thread before dispatching, rejecting unsupported when this connection does not hold it
- Command origin is createdBy user, creationSource server

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/removeTurn.ts`](removeTurn.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3Checkpoint`](#interface-T3Checkpoint) | type | ×1 | ×5 | The fork's checkpoint record, as far as the adapter reads it; the baseline has no run and ordinal 0. | `src/t3/checkpoints.ts:42-50` |
| [`capturedCheckpointProjection`](#interface-capturedCheckpointProjection) | function | ×1 | ×1 | The session's runs and checkpoint records (the baseline too), read once every completed run has its checkpoint. | `src/t3/checkpoints.ts:152-164` |
| [`rollbackTo`](#interface-rollbackTo) | function | ×1 | ×1 | Rolls the session back to `target` and resolves once the fork has restored transcript (and files when asked). | `src/t3/checkpoints.ts:82-99` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/checkpoints.ts:35` |
| [`T3CheckpointProjection`](#interface-T3CheckpointProjection) | type | ×0 | ×0 |  | `src/t3/checkpoints.ts:55` |
| [`checkpoints`](#interface-checkpoints) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:62-69` |
| [`diff`](#interface-diff) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:131-149` |
| [`fork`](#interface-fork) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:101-129` |
| [`rewind`](#interface-rewind) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:71-79` |
| [`splitUnifiedPatch`](#interface-splitUnifiedPatch) | function | ×0 | ×0 | One `FileDiff` per file section of a git unified patch. | `src/t3/checkpoints.ts:217-220` |

<a id="interface-T3Checkpoint"></a>

**`T3Checkpoint`** · `src/t3/checkpoints.ts:42-50` · type · ×1 files · ×5 uses

```ts
export type T3Checkpoint
```

The fork's checkpoint record, as far as the adapter reads it; the baseline has no run and ordinal 0.

<a id="interface-capturedCheckpointProjection"></a>

**`capturedCheckpointProjection`** · `src/t3/checkpoints.ts:152-164` · function · ×1 files · ×1 uses

```ts
export async function capturedCheckpointProjection(wire: Wire, id: SessionId): Promise<T3CheckpointProjection>
```

The session's runs and checkpoint records (the baseline too), read once every completed run has its checkpoint.

<a id="interface-rollbackTo"></a>

**`rollbackTo`** · `src/t3/checkpoints.ts:82-99` · function · ×1 files · ×1 uses

```ts
export async function rollbackTo(
  wire: Wire,
  id: SessionId,
  target: Pick<T3Checkpoint, "id" | "scopeId">,
  restoreFiles: boolean,
): Promise<void>
```

Rolls the session back to `target` and resolves once the fork has restored transcript (and files when asked).

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/checkpoints.ts:35` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-T3CheckpointProjection"></a>

**`T3CheckpointProjection`** · `src/t3/checkpoints.ts:55` · type · ×0 files · ×0 uses

```ts
export type T3CheckpointProjection
```

<a id="interface-checkpoints"></a>

**`checkpoints`** · `src/t3/checkpoints.ts:62-69` · function · ×0 files · ×0 uses

```ts
export async function checkpoints(wire: Wire, id: SessionId): Promise<Checkpoint[]>
```

<a id="interface-diff"></a>

**`diff`** · `src/t3/checkpoints.ts:131-149` · function · ×0 files · ×0 uses

```ts
export async function diff(
  wire: Wire,
  id: SessionId,
  range: { from?: CheckpointId; to?: CheckpointId } = {},
): Promise<FileDiff[]>
```

<a id="interface-fork"></a>

**`fork`** · `src/t3/checkpoints.ts:101-129` · function · ×0 files · ×0 uses

```ts
export async function fork(
  wire: Wire,
  definitions: ThreadDefinitions,
  id: SessionId,
  checkpointId?: CheckpointId,
): Promise<SessionSummary>
```

<a id="interface-rewind"></a>

**`rewind`** · `src/t3/checkpoints.ts:71-79` · function · ×0 files · ×0 uses

```ts
export async function rewind(
  wire: Wire,
  id: SessionId,
  checkpointId: CheckpointId,
  { restoreFiles = true }: { restoreFiles?: boolean } = {},
): Promise<void>
```

<a id="interface-splitUnifiedPatch"></a>

**`splitUnifiedPatch`** · `src/t3/checkpoints.ts:217-220` · function · ×0 files · ×0 uses

```ts
export function splitUnifiedPatch(patch: string): FileDiff[]
```

One `FileDiff` per file section of a git unified patch.
