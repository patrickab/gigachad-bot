# `ts/lock.ts`

Pid lock files so only one writer process holds a lock at a time, with stale-lock takeover (Linux only).

A lock file holds `<pid> <process start time>` read from /proc. It is made by writing a temp file and hard-linking it into place, so no reader sees a half-written lock and link fails if the lock exists. A lock whose holder no longer runs is renamed away, re-checked and removed, so a takeover cannot delete a lock another process just took. Used by the store (root lock) and logs (per-log lock).

Consumes:
- ts/util.ts (MemoryStoreError, ifMissing, isBusy)
- Linux /proc/<pid>/stat
- Bun.sleep

Provides:
- lockFile, unlockFile, lockHeld, procStart, withLock (retries while busy up to waitMs, abortable by signal)

Invariants:
- The lock is per process: callers in one process sharing a path must queue themselves (store/write.ts and log/records.ts do)
- unlockFile removes the file only when it names this process's pid
- A busy lock throws MemoryStoreError code busy

Facts:
- Link attempts: 2; retry interval 20 ms

## Directory

- [`ts/`](../ts.md)

## Imports

- [`ts/util.ts`](util.ts.md)

## Imported by

- [`ts/index.ts`](index.ts.md)
- [`ts/log/records.ts`](log/records.ts.md)
- [`ts/store/write.ts`](store/write.ts.md)
- [`ts/user_memory/edit.ts`](user_memory/edit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withLock`](#interface-withLock) | function | ×4 | ×3 | Runs `act` holding the lock file `path`, retrying while busy up to `waitMs`, then rethrows busy; an aborted `signal`… | `ts/lock.ts:102-124` |
| [`lockFile`](#interface-lockFile) | function | ×1 | ×0 | Takes the lock file `path` for this process; throws MemoryStoreError("busy", busy) while a live process holds it. | `ts/lock.ts:74-93` |
| [`lockHeld`](#interface-lockHeld) | function | ×1 | ×0 | Whether the lock file's holder still runs; false for a missing, empty or unreadable file. | `ts/lock.ts:36-39` |
| [`procStart`](#interface-procStart) | function | ×1 | ×0 | Start time of the running process `pid` (field 22 of /proc/&lt;pid>/stat), null when it does not run. | `ts/lock.ts:18-26` |
| [`unlockFile`](#interface-unlockFile) | function | ×1 | ×0 | Removes the lock file `path` if this process's pid is the one written in it; otherwise does nothing. | `ts/lock.ts:96-99` |

<a id="interface-withLock"></a>

**`withLock`** · `ts/lock.ts:102-124` · function · ×4 files · ×3 uses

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

**`lockFile`** · `ts/lock.ts:74-93` · function · ×1 files · ×0 uses

```ts
export async function lockFile(path: string, busy: string): Promise<void>
```

Takes the lock file `path` for this process; throws MemoryStoreError("busy", busy) while a live process holds it.

<a id="interface-lockHeld"></a>

**`lockHeld`** · `ts/lock.ts:36-39` · function · ×1 files · ×0 uses

```ts
export async function lockHeld(path: string): Promise<boolean>
```

Whether the lock file's holder still runs; false for a missing, empty or unreadable file.

<a id="interface-procStart"></a>

**`procStart`** · `ts/lock.ts:18-26` · function · ×1 files · ×0 uses

```ts
export async function procStart(pid: number): Promise<string | null>
```

Start time of the running process `pid` (field 22 of /proc/<pid>/stat), null when it does not run.

<a id="interface-unlockFile"></a>

**`unlockFile`** · `ts/lock.ts:96-99` · function · ×1 files · ×0 uses

```ts
export async function unlockFile(path: string): Promise<void>
```

Removes the lock file `path` if this process's pid is the one written in it; otherwise does nothing.
