# `ts/index.ts`

Library entry point: re-exports the store, log, lock and error utilities.
Entry: Library entry of the memory-store package (`import ... from "memory-store"`)

The package's single public surface (package.json export `.`). It forwards the store and log surfaces whole and a chosen subset of lock and util helpers; internal helpers like memory.ts and paths.ts details are not exported.

Consumes:
- ts/store/index.ts
- ts/log/index.ts
- ts/lock.ts
- ts/util.ts

Provides:
- All store and log exports
- lockFile, lockHeld, procStart, unlockFile, withLock
- MemoryStoreError, ifMissing, isBusy, jsonLines, writeAtomic, type ErrorCode

## Directory

- [`ts/`](../ts.md)

## Imports

- [`ts/lock.ts`](lock.ts.md)
- [`ts/log/index.ts`](log/index.ts.md)
- [`ts/store/index.ts`](store/index.ts.md)
- [`ts/util.ts`](util.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ErrorCode`](util.ts.md#interface-ErrorCode) | re-export | ×0 | ×0 | from ts/util.ts | `ts/index.ts:6` |
| [`MemoryStoreError`](util.ts.md#interface-MemoryStoreError) | re-export | ×0 | ×0 | from ts/util.ts | `ts/index.ts:5` |
| [`ifMissing`](util.ts.md#interface-ifMissing) | re-export | ×0 | ×0 | from ts/util.ts | `ts/index.ts:5` |
| [`isBusy`](util.ts.md#interface-isBusy) | re-export | ×0 | ×0 | from ts/util.ts | `ts/index.ts:5` |
| [`jsonLines`](util.ts.md#interface-jsonLines) | re-export | ×0 | ×0 | from ts/util.ts | `ts/index.ts:5` |
| [`lockFile`](lock.ts.md#interface-lockFile) | re-export | ×0 | ×0 | from ts/lock.ts | `ts/index.ts:4` |
| [`lockHeld`](lock.ts.md#interface-lockHeld) | re-export | ×0 | ×0 | from ts/lock.ts | `ts/index.ts:4` |
| [`procStart`](lock.ts.md#interface-procStart) | re-export | ×0 | ×0 | from ts/lock.ts | `ts/index.ts:4` |
| [`unlockFile`](lock.ts.md#interface-unlockFile) | re-export | ×0 | ×0 | from ts/lock.ts | `ts/index.ts:4` |
| [`withLock`](lock.ts.md#interface-withLock) | re-export | ×0 | ×0 | from ts/lock.ts | `ts/index.ts:4` |
| [`writeAtomic`](util.ts.md#interface-writeAtomic) | re-export | ×0 | ×0 | from ts/util.ts | `ts/index.ts:5` |

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `ts/index.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`ts/util.ts`](util.ts.md#interface-ErrorCode)

<a id="interface-MemoryStoreError"></a>

**`MemoryStoreError`** · `ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`ts/util.ts`](util.ts.md#interface-MemoryStoreError)

<a id="interface-ifMissing"></a>

**`ifMissing`** · `ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`ts/util.ts`](util.ts.md#interface-ifMissing)

<a id="interface-isBusy"></a>

**`isBusy`** · `ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`ts/util.ts`](util.ts.md#interface-isBusy)

<a id="interface-jsonLines"></a>

**`jsonLines`** · `ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`ts/util.ts`](util.ts.md#interface-jsonLines)

<a id="interface-lockFile"></a>

**`lockFile`** · `ts/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`ts/lock.ts`](lock.ts.md#interface-lockFile)

<a id="interface-lockHeld"></a>

**`lockHeld`** · `ts/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`ts/lock.ts`](lock.ts.md#interface-lockHeld)

<a id="interface-procStart"></a>

**`procStart`** · `ts/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`ts/lock.ts`](lock.ts.md#interface-procStart)

<a id="interface-unlockFile"></a>

**`unlockFile`** · `ts/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`ts/lock.ts`](lock.ts.md#interface-unlockFile)

<a id="interface-withLock"></a>

**`withLock`** · `ts/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`ts/lock.ts`](lock.ts.md#interface-withLock)

<a id="interface-writeAtomic"></a>

**`writeAtomic`** · `ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`ts/util.ts`](util.ts.md#interface-writeAtomic)
