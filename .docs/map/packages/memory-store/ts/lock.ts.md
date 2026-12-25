# `packages/memory-store/ts/lock.ts`

File locks that let only one process at a time write to a memory store or log.

Many agents and commands can share one memory folder without a server. A lock file naming the process that holds it keeps their writes apart, and a lock left behind by a crashed process is taken over.

Consumes:
- Linux `/proc`, for a process's start time

Provides:
- Running a piece of work under a lock, waiting up to a limit and then failing as busy
- Checks whether a lock is held and whether a process still runs

Invariants:
- A holder is identified by process id and start time, so a reused process id never looks like the old holder
- Callers of `withLock` in one process queue per lock path in call order, since the file alone cannot tell them apart; `lockFile` called directly does not queue and fails as busy at once
- A lock file appears complete or not at all: it is written aside and then linked into place
- A stale lock is removed only while holding `<path>.takeover` and after reading it again under that lock; a removal outside it could delete the live lock of another taker and give two holders
- An abort ends only the waiting, never work that already runs

State:
- The lock file on disk, holding `<pid> <start time>`
- `<path>.takeover` beside it while a stale lock is being removed, a lock file of the same form
- The queue of waiting callers per path, in this process's memory

Facts:
- A takeover lock left by a crashed taker is itself stale and taken over the same way, through a takeover lock of its own
- `lockFile` also fails as busy while another taker is removing the stale lock
- The wait limit starts at the caller's turn, not while it queues behind callers of its own process
- Work under a lock must not take the same lock again: it would wait for itself
- It works on Linux only

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imports

- [`packages/memory-store/ts/util.ts`](util.ts.md)

## Imported by

- [`packages/memory-store/ts/index.ts`](index.ts.md)
- [`packages/memory-store/ts/log/records.ts`](log/records.ts.md)
- [`packages/memory-store/ts/slot-pool.ts`](slot-pool.ts.md)
- [`packages/memory-store/ts/store/write.ts`](store/write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withLock`](#interface-withLock) | function | ×5 | ×4 | Runs `act` holding the lock file `path`, after this process's earlier callers on `path`. | `packages/memory-store/ts/lock.ts:146-173` |
| [`lockFile`](#interface-lockFile) | function | ×2 | ×1 | Takes the lock file `path` for this process; throws MemoryStoreError("busy", busy) while a live process holds it. | `packages/memory-store/ts/lock.ts:84-103` |
| [`lockHeld`](#interface-lockHeld) | function | ×2 | ×1 | Whether the lock file's holder still runs; false for a missing, empty or unreadable file. | `packages/memory-store/ts/lock.ts:46-49` |
| [`procAlive`](#interface-procAlive) | function | ×2 | ×1 | Liveness from `/proc`: the pid runs and its start time is `start`, which a reused pid never repeats. | `packages/memory-store/ts/lock.ts:34-36` |
| [`procStart`](#interface-procStart) | function | ×2 | ×1 | Start time of the running process `pid` (field 22 of /proc/&lt;pid>/stat), null when it does not run. | `packages/memory-store/ts/lock.ts:23-31` |
| [`unlockFile`](#interface-unlockFile) | function | ×2 | ×1 | Removes the lock file `path` if this process's pid is the one written in it; otherwise does nothing. | `packages/memory-store/ts/lock.ts:106-109` |

<a id="interface-withLock"></a>

**`withLock`** · `packages/memory-store/ts/lock.ts:146-173` · function · ×5 files · ×4 uses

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

**`lockFile`** · `packages/memory-store/ts/lock.ts:84-103` · function · ×2 files · ×1 uses

```ts
export async function lockFile(path: string, busy: string): Promise<void>
```

Takes the lock file `path` for this process; throws MemoryStoreError("busy", busy) while a live process holds it.

<a id="interface-lockHeld"></a>

**`lockHeld`** · `packages/memory-store/ts/lock.ts:46-49` · function · ×2 files · ×1 uses

```ts
export async function lockHeld(path: string): Promise<boolean>
```

Whether the lock file's holder still runs; false for a missing, empty or unreadable file.

<a id="interface-procAlive"></a>

**`procAlive`** · `packages/memory-store/ts/lock.ts:34-36` · function · ×2 files · ×1 uses

```ts
export async function procAlive(pid: number, start: string): Promise<boolean>
```

Liveness from `/proc`: the pid runs and its start time is `start`, which a reused pid never repeats.

<a id="interface-procStart"></a>

**`procStart`** · `packages/memory-store/ts/lock.ts:23-31` · function · ×2 files · ×1 uses

```ts
export async function procStart(pid: number): Promise<string | null>
```

Start time of the running process `pid` (field 22 of /proc/<pid>/stat), null when it does not run.

<a id="interface-unlockFile"></a>

**`unlockFile`** · `packages/memory-store/ts/lock.ts:106-109` · function · ×2 files · ×1 uses

```ts
export async function unlockFile(path: string): Promise<void>
```

Removes the lock file `path` if this process's pid is the one written in it; otherwise does nothing.
