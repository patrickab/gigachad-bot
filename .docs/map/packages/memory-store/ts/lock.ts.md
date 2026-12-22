# `packages/memory-store/ts/lock.ts`

Pid lock files for one writer process at a time per path, Linux only (/proc).

A lock file holds pid and process start time; a holder that no longer runs leaves a stale lock the next lockFile takes over. The lock is per process, so in-process callers sharing a path must queue themselves.

Consumes:
- /proc/<pid>/stat
- MemoryStoreError busy from util.ts

Provides:
- lockFile, unlockFile, lockHeld, procStart, withLock(path, busy, waitMs, act, signal?)

Invariants:
- withLock does not queue same-process callers: two in-process holders can race, since a waiter may take a lock for stale at the instant its holder replaces it

Facts:
- Three callers add the same per-process queue around withLock: log/records.ts Log.locked, store/write.ts withRootLock, user_memory/edit.ts withWriterLock
- agent-factory calls withLock directly without a queue (agents/scout-runner.ts:103, base/dependency-checkouts.ts:65)

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imports

- [`packages/memory-store/ts/util.ts`](util.ts.md)

## Imported by

- [`packages/memory-store/ts/index.ts`](index.ts.md)
- [`packages/memory-store/ts/log/records.ts`](log/records.ts.md)
- [`packages/memory-store/ts/store/write.ts`](store/write.ts.md)
- [`packages/memory-store/ts/user_memory/edit.ts`](user_memory/edit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withLock`](#interface-withLock) | function | ×4 | ×3 | Runs `act` holding the lock file `path`, retrying while busy up to `waitMs`, then rethrows busy; an aborted `signal`… | `packages/memory-store/ts/lock.ts:102-124` |
| [`lockFile`](#interface-lockFile) | function | ×1 | ×0 | Takes the lock file `path` for this process; throws MemoryStoreError("busy", busy) while a live process holds it. | `packages/memory-store/ts/lock.ts:74-93` |
| [`lockHeld`](#interface-lockHeld) | function | ×1 | ×0 | Whether the lock file's holder still runs; false for a missing, empty or unreadable file. | `packages/memory-store/ts/lock.ts:36-39` |
| [`procStart`](#interface-procStart) | function | ×1 | ×0 | Start time of the running process `pid` (field 22 of /proc/&lt;pid>/stat), null when it does not run. | `packages/memory-store/ts/lock.ts:18-26` |
| [`unlockFile`](#interface-unlockFile) | function | ×1 | ×0 | Removes the lock file `path` if this process's pid is the one written in it; otherwise does nothing. | `packages/memory-store/ts/lock.ts:96-99` |

<a id="interface-withLock"></a>

**`withLock`** · `packages/memory-store/ts/lock.ts:102-124` · function · ×4 files · ×3 uses

```ts
export async function withLock<T>(
  path: string,
  busy: string,
  waitMs: number,
  act: () => Promise<T>,
  signal?: AbortSignal,
): Promise<T>
```

Runs `act` holding the lock file `path`, retrying while busy up to `waitMs`, then rethrows busy; an aborted `signal` ends the wait.

<a id="interface-lockFile"></a>

**`lockFile`** · `packages/memory-store/ts/lock.ts:74-93` · function · ×1 files · ×0 uses

```ts
export async function lockFile(path: string, busy: string): Promise<void>
```

Takes the lock file `path` for this process; throws MemoryStoreError("busy", busy) while a live process holds it.

<a id="interface-lockHeld"></a>

**`lockHeld`** · `packages/memory-store/ts/lock.ts:36-39` · function · ×1 files · ×0 uses

```ts
export async function lockHeld(path: string): Promise<boolean>
```

Whether the lock file's holder still runs; false for a missing, empty or unreadable file.

<a id="interface-procStart"></a>

**`procStart`** · `packages/memory-store/ts/lock.ts:18-26` · function · ×1 files · ×0 uses

```ts
export async function procStart(pid: number): Promise<string | null>
```

Start time of the running process `pid` (field 22 of /proc/<pid>/stat), null when it does not run.

<a id="interface-unlockFile"></a>

**`unlockFile`** · `packages/memory-store/ts/lock.ts:96-99` · function · ×1 files · ×0 uses

```ts
export async function unlockFile(path: string): Promise<void>
```

Removes the lock file `path` if this process's pid is the one written in it; otherwise does nothing.
