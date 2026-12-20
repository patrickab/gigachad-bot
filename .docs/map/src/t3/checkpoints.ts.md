# `src/t3/checkpoints.ts`

Lists, rewinds to, forks from and diffs checkpoints on the t3 fork.

Consumes:
- orchestration.getThreadProjection (runs, checkpoints)
- orchestration.dispatchCommand checkpoint.rollback and thread.fork
- orchestration.getTurnDiff

Provides:
- checkpoints, rewind, fork, diff, splitUnifiedPatch
- CAPABILITIES: checkpoints, fork, diffs

Invariants:
- rewind sends restoreFiles from its option, default true (files restored); false rewinds the conversation only and leaves workspace files
- rewind subscribes before dispatching and resolves on the provider-thread.updated the fork commits
- Listing waits until every completed run names its checkpoint
- fork PUTs the source's agent definition for the new thread before dispatching
- A forked thread shares its source's workspace: the fork refuses a file-restoring rewind there; a conversation-only one should work (read from the fork source, not run)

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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/checkpoints.ts:33` |
| [`checkpoints`](#interface-checkpoints) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:59-66` |
| [`diff`](#interface-diff) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:118-136` |
| [`fork`](#interface-fork) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:88-116` |
| [`rewind`](#interface-rewind) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:68-86` |
| [`splitUnifiedPatch`](#interface-splitUnifiedPatch) | function | ×0 | ×0 | One `FileDiff` per file section of a git unified patch. | `src/t3/checkpoints.ts:199-202` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/checkpoints.ts:33` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-checkpoints"></a>

**`checkpoints`** · `src/t3/checkpoints.ts:59-66` · function · ×0 files · ×0 uses

```ts
export async function checkpoints(wire: Wire, id: SessionId): Promise<Checkpoint[]>
```

<a id="interface-diff"></a>

**`diff`** · `src/t3/checkpoints.ts:118-136` · function · ×0 files · ×0 uses

```ts
export async function diff(
  wire: Wire,
  id: SessionId,
  range: { from?: CheckpointId; to?: CheckpointId } = {},
): Promise<FileDiff[]>
```

<a id="interface-fork"></a>

**`fork`** · `src/t3/checkpoints.ts:88-116` · function · ×0 files · ×0 uses

```ts
export async function fork(
  wire: Wire,
  definitions: ThreadDefinitions,
  id: SessionId,
  checkpointId?: CheckpointId,
): Promise<SessionSummary>
```

<a id="interface-rewind"></a>

**`rewind`** · `src/t3/checkpoints.ts:68-86` · function · ×0 files · ×0 uses

```ts
export async function rewind(
  wire: Wire,
  id: SessionId,
  checkpointId: CheckpointId,
  { restoreFiles = true }: { restoreFiles?: boolean } = {},
): Promise<void>
```

<a id="interface-splitUnifiedPatch"></a>

**`splitUnifiedPatch`** · `src/t3/checkpoints.ts:199-202` · function · ×0 files · ×0 uses

```ts
export function splitUnifiedPatch(patch: string): FileDiff[]
```

One `FileDiff` per file section of a git unified patch.
