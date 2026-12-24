# `packages/agent-factory/src/pool/reading-folders.ts`

The pool of reading folders: where the roles that only read work (orchestrator, architect, scout, reviewer, committer),…

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](pi-slots.ts.md)
- [`packages/agent-factory/src/pool/pool.ts`](pool.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lookReadingFolders`](#interface-lookReadingFolders) | function | ×3 | ×3 | The pool as it is, read without a lock: the shape of `lookPiSlots`. | `packages/agent-factory/src/pool/reading-folders.ts:53-55` |
| [`acquireReadingFolder`](#interface-acquireReadingFolder) | function | ×1 | ×1 | A lease on a reading folder of `repo` whose files are exactly `commit`; null when `stop()` turned true while queued. A… | `packages/agent-factory/src/pool/reading-folders.ts:39-50` |
| [`readingFolderCap`](#interface-readingFolderCap) | function | ×0 | ×0 | The machine-wide number of reading folders: `FACTORY_READING_FOLDERS` when a positive integer, else by memory. | `packages/agent-factory/src/pool/reading-folders.ts:22-24` |

<a id="interface-lookReadingFolders"></a>

**`lookReadingFolders`** · `packages/agent-factory/src/pool/reading-folders.ts:53-55` · function · ×3 files · ×3 uses

```ts
export async function lookReadingFolders(): Promise<PiSlotsLook>
```

The pool as it is, read without a lock: the shape of `lookPiSlots`.

<a id="interface-acquireReadingFolder"></a>

**`acquireReadingFolder`** · `packages/agent-factory/src/pool/reading-folders.ts:39-50` · function · ×1 files · ×1 uses

```ts
export async function acquireReadingFolder(input: {
  repo: string;
  commit: string;
  dependencies?: SlotDependencies;
  owner: SlotOwner;
  prefer?: string;
  child?: boolean;
  stop: () => boolean;
}): Promise<SlotLease | null>
```

A lease on a reading folder of `repo` whose files are exactly `commit`; null when `stop()` turned true while queued.
A `child` never queues, so it never gets null. `prefer`: the folder to take while free.

<a id="interface-readingFolderCap"></a>

**`readingFolderCap`** · `packages/agent-factory/src/pool/reading-folders.ts:22-24` · function · ×0 files · ×0 uses

```ts
export function readingFolderCap(env: Record<string, string | undefined>, memoryBytes: number): number
```

The machine-wide number of reading folders: `FACTORY_READING_FOLDERS` when a positive integer, else by memory.
