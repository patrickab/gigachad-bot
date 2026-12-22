# `packages/memory-store/ts/index.ts`

memory-store library entry.

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imports

- [`packages/memory-store/ts/lock.ts`](lock.ts.md)
- [`packages/memory-store/ts/log/index.ts`](log/index.ts.md)
- [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md)
- [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md)
- [`packages/memory-store/ts/store/index.ts`](store/index.ts.md)
- [`packages/memory-store/ts/util.ts`](util.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/module-map/render.ts`](repo_map/module-map/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](repo_map/notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](repo_map/notes/versions.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](repo_map/pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/render/render.ts`](repo_map/render/render.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](repo_map/store.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](repo_map/views/render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Item`](log/records.ts.md#interface-Item) | re-export | ×3 | ×5 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/index.ts:3` |
| [`Log`](log/records.ts.md#interface-Log) | re-export | ×3 | ×7 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/index.ts:3` |
| [`ifMissing`](util.ts.md#interface-ifMissing) | re-export | ×3 | ×4 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |
| [`Action`](log/records.ts.md#interface-Action) | re-export | ×2 | ×3 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/index.ts:3` |
| [`TreeNode`](render/tree.ts.md#interface-TreeNode) | re-export | ×2 | ×3 | from packages/memory-store/ts/render/tree.ts | `packages/memory-store/ts/index.ts:5` |
| [`line`](log/records.ts.md#interface-line) | re-export | ×2 | ×7 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/index.ts:3` |
| [`record`](log/records.ts.md#interface-record) | re-export | ×2 | ×3 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/index.ts:3` |
| [`renderTree`](render/tree.ts.md#interface-renderTree) | re-export | ×2 | ×2 | from packages/memory-store/ts/render/tree.ts | `packages/memory-store/ts/index.ts:4` |
| [`text`](log/records.ts.md#interface-text) | re-export | ×2 | ×4 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/index.ts:3` |
| [`Field`](log/records.ts.md#interface-Field) | re-export | ×1 | ×1 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/index.ts:3` |
| [`MemoryStoreError`](util.ts.md#interface-MemoryStoreError) | re-export | ×1 | ×1 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |
| [`SyncResult`](render/sync.ts.md#interface-SyncResult) | re-export | ×1 | ×1 | from packages/memory-store/ts/render/sync.ts | `packages/memory-store/ts/index.ts:7` |
| [`createMemoryStore`](store/write.ts.md#interface-createMemoryStore) | re-export | ×1 | ×1 | from packages/memory-store/ts/store/write.ts | `packages/memory-store/ts/index.ts:2` |
| [`defaultRoot`](store/paths.ts.md#interface-defaultRoot) | re-export | ×1 | ×2 | from packages/memory-store/ts/store/paths.ts | `packages/memory-store/ts/index.ts:2` |
| [`json`](log/records.ts.md#interface-json) | re-export | ×1 | ×1 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/index.ts:3` |
| [`lines`](log/records.ts.md#interface-lines) | re-export | ×1 | ×5 | from packages/memory-store/ts/log/records.ts | `packages/memory-store/ts/index.ts:3` |
| [`syncPages`](render/sync.ts.md#interface-syncPages) | re-export | ×1 | ×1 | from packages/memory-store/ts/render/sync.ts | `packages/memory-store/ts/index.ts:6` |
| [`writeAtomic`](util.ts.md#interface-writeAtomic) | re-export | ×1 | ×1 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |
| [`ErrorCode`](util.ts.md#interface-ErrorCode) | re-export | ×0 | ×0 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:10` |
| [`SyncOptions`](render/sync.ts.md#interface-SyncOptions) | re-export | ×0 | ×0 | from packages/memory-store/ts/render/sync.ts | `packages/memory-store/ts/index.ts:7` |
| [`TreeRenderOptions`](render/tree.ts.md#interface-TreeRenderOptions) | re-export | ×0 | ×0 | from packages/memory-store/ts/render/tree.ts | `packages/memory-store/ts/index.ts:5` |
| [`isBusy`](util.ts.md#interface-isBusy) | re-export | ×0 | ×0 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |
| [`jsonLines`](util.ts.md#interface-jsonLines) | re-export | ×0 | ×0 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |
| [`lockFile`](lock.ts.md#interface-lockFile) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`lockHeld`](lock.ts.md#interface-lockHeld) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`procStart`](lock.ts.md#interface-procStart) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`unlockFile`](lock.ts.md#interface-unlockFile) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`withLock`](lock.ts.md#interface-withLock) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |

<a id="interface-Item"></a>

**`Item`** · `packages/memory-store/ts/index.ts:3` · re-export · ×3 files · ×5 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-Item)

<a id="interface-Log"></a>

**`Log`** · `packages/memory-store/ts/index.ts:3` · re-export · ×3 files · ×7 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-Log)

<a id="interface-ifMissing"></a>

**`ifMissing`** · `packages/memory-store/ts/index.ts:9` · re-export · ×3 files · ×4 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-ifMissing)

<a id="interface-Action"></a>

**`Action`** · `packages/memory-store/ts/index.ts:3` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-Action)

<a id="interface-TreeNode"></a>

**`TreeNode`** · `packages/memory-store/ts/index.ts:5` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md#interface-TreeNode)

<a id="interface-line"></a>

**`line`** · `packages/memory-store/ts/index.ts:3` · re-export · ×2 files · ×7 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-line)

<a id="interface-record"></a>

**`record`** · `packages/memory-store/ts/index.ts:3` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-record)

<a id="interface-renderTree"></a>

**`renderTree`** · `packages/memory-store/ts/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md#interface-renderTree)

<a id="interface-text"></a>

**`text`** · `packages/memory-store/ts/index.ts:3` · re-export · ×2 files · ×4 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-text)

<a id="interface-Field"></a>

**`Field`** · `packages/memory-store/ts/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-Field)

<a id="interface-MemoryStoreError"></a>

**`MemoryStoreError`** · `packages/memory-store/ts/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-MemoryStoreError)

<a id="interface-SyncResult"></a>

**`SyncResult`** · `packages/memory-store/ts/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md#interface-SyncResult)

<a id="interface-createMemoryStore"></a>

**`createMemoryStore`** · `packages/memory-store/ts/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/store/write.ts`](store/write.ts.md#interface-createMemoryStore)

<a id="interface-defaultRoot"></a>

**`defaultRoot`** · `packages/memory-store/ts/index.ts:2` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md#interface-defaultRoot)

<a id="interface-json"></a>

**`json`** · `packages/memory-store/ts/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-json)

<a id="interface-lines"></a>

**`lines`** · `packages/memory-store/ts/index.ts:3` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/log/records.ts`](log/records.ts.md#interface-lines)

<a id="interface-syncPages"></a>

**`syncPages`** · `packages/memory-store/ts/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md#interface-syncPages)

<a id="interface-writeAtomic"></a>

**`writeAtomic`** · `packages/memory-store/ts/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-writeAtomic)

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `packages/memory-store/ts/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-ErrorCode)

<a id="interface-SyncOptions"></a>

**`SyncOptions`** · `packages/memory-store/ts/index.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md#interface-SyncOptions)

<a id="interface-TreeRenderOptions"></a>

**`TreeRenderOptions`** · `packages/memory-store/ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md#interface-TreeRenderOptions)

<a id="interface-isBusy"></a>

**`isBusy`** · `packages/memory-store/ts/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-isBusy)

<a id="interface-jsonLines"></a>

**`jsonLines`** · `packages/memory-store/ts/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-jsonLines)

<a id="interface-lockFile"></a>

**`lockFile`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-lockFile)

<a id="interface-lockHeld"></a>

**`lockHeld`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-lockHeld)

<a id="interface-procStart"></a>

**`procStart`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-procStart)

<a id="interface-unlockFile"></a>

**`unlockFile`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-unlockFile)

<a id="interface-withLock"></a>

**`withLock`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-withLock)
