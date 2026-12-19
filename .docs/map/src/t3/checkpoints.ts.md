# `src/t3/checkpoints.ts`

Checkpoints on the t3 fork: listing them, rewinding to one, forking from one and diffing between them.

## Directory

- [`src/t3/`](../t3.md)

## Imports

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
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/checkpoints.ts:28` |
| [`checkpoints`](#interface-checkpoints) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:54-61` |
| [`diff`](#interface-diff) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:102-120` |
| [`fork`](#interface-fork) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:78-100` |
| [`rewind`](#interface-rewind) | function | ×0 | ×0 |  | `src/t3/checkpoints.ts:63-76` |
| [`splitUnifiedPatch`](#interface-splitUnifiedPatch) | function | ×0 | ×0 | One `FileDiff` per file section of a git unified patch. | `src/t3/checkpoints.ts:183-186` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/checkpoints.ts:28` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-checkpoints"></a>

**`checkpoints`** · `src/t3/checkpoints.ts:54-61` · function · ×0 files · ×0 uses

```ts
export async function checkpoints(wire: Wire, id: SessionId): Promise<Checkpoint[]>
```

<a id="interface-diff"></a>

**`diff`** · `src/t3/checkpoints.ts:102-120` · function · ×0 files · ×0 uses

```ts
export async function diff(
  wire: Wire,
  id: SessionId,
  range: { from?: CheckpointId; to?: CheckpointId } = {},
): Promise<FileDiff[]>
```

<a id="interface-fork"></a>

**`fork`** · `src/t3/checkpoints.ts:78-100` · function · ×0 files · ×0 uses

```ts
export async function fork(wire: Wire, id: SessionId, checkpointId?: CheckpointId): Promise<SessionSummary>
```

<a id="interface-rewind"></a>

**`rewind`** · `src/t3/checkpoints.ts:63-76` · function · ×0 files · ×0 uses

```ts
export async function rewind(wire: Wire, id: SessionId, checkpointId: CheckpointId): Promise<void>
```

<a id="interface-splitUnifiedPatch"></a>

**`splitUnifiedPatch`** · `src/t3/checkpoints.ts:183-186` · function · ×0 files · ×0 uses

```ts
export function splitUnifiedPatch(patch: string): FileDiff[]
```

One `FileDiff` per file section of a git unified patch.
