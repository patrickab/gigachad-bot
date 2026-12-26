# `packages/memory-store/ts/index.ts`

Public entry of the memory-store library: memory stores, logs, rendering, page sync and file locks.
Entry: The memory-store library, imported as `memory-store`

Provides:
- Everything another package may import as `memory-store`

Invariants:
- Nothing of the repository map or the user memory is exported here; each has its own package entry

Facts:
- Store and log modules are re-exported whole, so any new export there becomes public API; the other modules are listed name by name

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

- [`packages/memory-store/ts/plugin-kit.ts`](plugin-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ErrorCode`](util.ts.md#interface-ErrorCode) | re-export | ×0 | ×0 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:10` |
| [`MemoryStoreError`](util.ts.md#interface-MemoryStoreError) | re-export | ×0 | ×0 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |
| [`SyncOptions`](render/sync.ts.md#interface-SyncOptions) | re-export | ×0 | ×0 | from packages/memory-store/ts/render/sync.ts | `packages/memory-store/ts/index.ts:7` |
| [`SyncResult`](render/sync.ts.md#interface-SyncResult) | re-export | ×0 | ×0 | from packages/memory-store/ts/render/sync.ts | `packages/memory-store/ts/index.ts:7` |
| [`TreeNode`](render/tree.ts.md#interface-TreeNode) | re-export | ×0 | ×0 | from packages/memory-store/ts/render/tree.ts | `packages/memory-store/ts/index.ts:5` |
| [`TreeRenderOptions`](render/tree.ts.md#interface-TreeRenderOptions) | re-export | ×0 | ×0 | from packages/memory-store/ts/render/tree.ts | `packages/memory-store/ts/index.ts:5` |
| [`handLockFile`](lock.ts.md#interface-handLockFile) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`ifMissing`](util.ts.md#interface-ifMissing) | re-export | ×0 | ×0 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |
| [`isBusy`](util.ts.md#interface-isBusy) | re-export | ×0 | ×0 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |
| [`jsonLines`](util.ts.md#interface-jsonLines) | re-export | ×0 | ×0 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |
| [`lockFile`](lock.ts.md#interface-lockFile) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`lockHeld`](lock.ts.md#interface-lockHeld) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`lockHolderPid`](lock.ts.md#interface-lockHolderPid) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`procAlive`](lock.ts.md#interface-procAlive) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`procStart`](lock.ts.md#interface-procStart) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`renderTree`](render/tree.ts.md#interface-renderTree) | re-export | ×0 | ×0 | from packages/memory-store/ts/render/tree.ts | `packages/memory-store/ts/index.ts:4` |
| [`syncPages`](render/sync.ts.md#interface-syncPages) | re-export | ×0 | ×0 | from packages/memory-store/ts/render/sync.ts | `packages/memory-store/ts/index.ts:6` |
| [`unlockFile`](lock.ts.md#interface-unlockFile) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`withLock`](lock.ts.md#interface-withLock) | re-export | ×0 | ×0 | from packages/memory-store/ts/lock.ts | `packages/memory-store/ts/index.ts:8` |
| [`writeAtomic`](util.ts.md#interface-writeAtomic) | re-export | ×0 | ×0 | from packages/memory-store/ts/util.ts | `packages/memory-store/ts/index.ts:9` |

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `packages/memory-store/ts/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-ErrorCode)

<a id="interface-MemoryStoreError"></a>

**`MemoryStoreError`** · `packages/memory-store/ts/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-MemoryStoreError)

<a id="interface-SyncOptions"></a>

**`SyncOptions`** · `packages/memory-store/ts/index.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md#interface-SyncOptions)

<a id="interface-SyncResult"></a>

**`SyncResult`** · `packages/memory-store/ts/index.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md#interface-SyncResult)

<a id="interface-TreeNode"></a>

**`TreeNode`** · `packages/memory-store/ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md#interface-TreeNode)

<a id="interface-TreeRenderOptions"></a>

**`TreeRenderOptions`** · `packages/memory-store/ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md#interface-TreeRenderOptions)

<a id="interface-handLockFile"></a>

**`handLockFile`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-handLockFile)

<a id="interface-ifMissing"></a>

**`ifMissing`** · `packages/memory-store/ts/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-ifMissing)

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

<a id="interface-lockHolderPid"></a>

**`lockHolderPid`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-lockHolderPid)

<a id="interface-procAlive"></a>

**`procAlive`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-procAlive)

<a id="interface-procStart"></a>

**`procStart`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-procStart)

<a id="interface-renderTree"></a>

**`renderTree`** · `packages/memory-store/ts/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md#interface-renderTree)

<a id="interface-syncPages"></a>

**`syncPages`** · `packages/memory-store/ts/index.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md#interface-syncPages)

<a id="interface-unlockFile"></a>

**`unlockFile`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-unlockFile)

<a id="interface-withLock"></a>

**`withLock`** · `packages/memory-store/ts/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/lock.ts`](lock.ts.md#interface-withLock)

<a id="interface-writeAtomic"></a>

**`writeAtomic`** · `packages/memory-store/ts/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/util.ts`](util.ts.md#interface-writeAtomic)
