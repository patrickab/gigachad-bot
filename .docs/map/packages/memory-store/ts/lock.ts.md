# `packages/memory-store/ts/lock.ts`

Pid lock files for one writer process at a time per path, Linux only (/proc).

A lock file holds pid and process start time; a holder that no longer runs leaves a stale lock the next lockFile takes over. Because the lock is per process, withLock also queues the callers of its own process per path, so no caller needs a queue of its own.

Consumes:
- /proc/<pid>/stat
- MemoryStoreError busy from util.ts

Provides:
- lockFile, unlockFile, lockHeld, procStart, withLock(path, busy, waitMs, act, signal?)

Invariants:
- withLock runs this process's callers of one path one at a time in call order; different paths do not wait for each other
- waitMs bounds only the wait on the lock file, counted from the caller's turn, not the time queued in-process
- A caller whose act or lock wait rejects still ends its turn; the callers behind it run
- An abort ends a wait (queue or lock file) with busy, never a running act; an aborted queued caller keeps the order of the callers behind it
- The per-path queue entry is dropped once the last queued turn ends

State:
- Module-level map of lock path to the end of the last queued caller's turn

Facts:
- Log.locked (log/records.ts), withRootLock (store/write.ts), withWriterLock (user_memory/edit.ts) and agent-factory's callers call withLock directly

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imports

- [`packages/memory-store/ts/util.ts`](util.ts.md)

## Imported by

- [`packages/memory-store/ts/index.ts`](index.ts.md)
- [`packages/memory-store/ts/log/records.ts`](log/records.ts.md)
- [`packages/memory-store/ts/store/write.ts`](store/write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withLock`](#interface-withLock) | function | ×4 | ×3 | Runs `act` holding the lock file `path`, after this process's earlier callers on `path`. | `packages/memory-store/ts/lock.ts:138-165` |
| [`lockFile`](#interface-lockFile) | function | ×1 | ×0 | Takes the lock file `path` for this process; throws MemoryStoreError("busy", busy) while a live process holds it. | `packages/memory-store/ts/lock.ts:76-95` |
| [`lockHeld`](#interface-lockHeld) | function | ×1 | ×0 | Whether the lock file's holder still runs; false for a missing, empty or unreadable file. | `packages/memory-store/ts/lock.ts:38-41` |
| [`procStart`](#interface-procStart) | function | ×1 | ×0 | Start time of the running process `pid` (field 22 of /proc/&lt;pid>/stat), null when it does not run. | `packages/memory-store/ts/lock.ts:20-28` |
| [`unlockFile`](#interface-unlockFile) | function | ×1 | ×0 | Removes the lock file `path` if this process's pid is the one written in it; otherwise does nothing. | `packages/memory-store/ts/lock.ts:98-101` |

<a id="interface-withLock"></a>

**`withLock`** · `packages/memory-store/ts/lock.ts:138-165` · function · ×4 files · ×3 uses

```ts
export async function withLock<T>(
  path: string,
  busy: string,
  waitMs: number,
  act: () => Promise<T>,
  signal?: AbortSignal,
): Promise<T>
```

Runs `act` holding the lock file `path`, after this process's earlier callers on `path`.
- Retries a lock file held by another process up to `waitMs` from the caller's turn, then rethrows busy
- An aborted `signal` ends the wait in the queue or on the lock file with busy; `act` then never runs

<a id="interface-lockFile"></a>

**`lockFile`** · `packages/memory-store/ts/lock.ts:76-95` · function · ×1 files · ×0 uses

```ts
export async function lockFile(path: string, busy: string): Promise<void>
```

Takes the lock file `path` for this process; throws MemoryStoreError("busy", busy) while a live process holds it.

<a id="interface-lockHeld"></a>

**`lockHeld`** · `packages/memory-store/ts/lock.ts:38-41` · function · ×1 files · ×0 uses

```ts
export async function lockHeld(path: string): Promise<boolean>
```

Whether the lock file's holder still runs; false for a missing, empty or unreadable file.

<a id="interface-procStart"></a>

**`procStart`** · `packages/memory-store/ts/lock.ts:20-28` · function · ×1 files · ×0 uses

```ts
export async function procStart(pid: number): Promise<string | null>
```

Start time of the running process `pid` (field 22 of /proc/<pid>/stat), null when it does not run.

<a id="interface-unlockFile"></a>

**`unlockFile`** · `packages/memory-store/ts/lock.ts:98-101` · function · ×1 files · ×0 uses

```ts
export async function unlockFile(path: string): Promise<void>
```

Removes the lock file `path` if this process's pid is the one written in it; otherwise does nothing.
