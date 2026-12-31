# `packages/harness-bridge/src/pi/service/outsideWriters.ts`

Decides whether a Pi started outside the service, such as one in a terminal, has a session open.

Two programs writing one session file would tangle its conversation, and Pi leaves no lock to see. This module therefore judges by the running processes and by who last wrote the file, and its answer makes the service refuse to write.

Consumes:
- Linux process information, read anew for every check
- The session's facts: its file, workspace, creation time and last write by someone other than the service

Provides:
- The outside process that holds a session, or none
- A decision that is a pure function of processes and session facts, separate from reading them

Invariants:
- The service's own Pi processes never count: they are recognised as its descendants
- A session whose file does not exist is held by nobody
- The process list is read without blocking the event loop, which streams every session's events

Facts:
- It is a heuristic: a terminal Pi whose command line names no session counts only for sessions of its working folder, and only once the file was written from outside after that Pi started
- A Pi whose command line names a session holds only the sessions that name fits, no others in the same folder; a partial id fits every session whose id starts with it
- A Pi in RPC mode that names no session holds only sessions of its working folder created up to 30 seconds after its start
- A Pi run with `--no-session` holds none
- A process counts as Pi when its command line starts with the service's Pi command or its program is named `pi`
- Start times are derived from the uptime, so a changed wall clock shifts them; one second of tolerance is allowed
- Processes that vanish or cannot be read are skipped, so another user's Pi is not seen
- Of a process that is no Pi and no ancestor of one only `cmdline` is read; 100 processes are read at a time to bound the open files
- The reads are asynchronous on purpose: the kernel holds back a read of `/proc/<pid>/cmdline` while that process dumps core (skills/analyze-performance/open-measurements.md)

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/writerLock.ts`](writerLock.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PROCESS_DIRECTORY`](#interface-PROCESS_DIRECTORY) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/outsideWriters.ts:32` |
| [`SessionFacts`](#interface-SessionFacts) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/outsideWriters.ts:20-28` |
| [`listProcesses`](#interface-listProcesses) | function | ×1 | ×1 | The running Pi processes and their ancestors. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:119-139` |
| [`outsideWriterOf`](#interface-outsideWriterOf) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/outsideWriters.ts:55-69` |
| [`ProcessEntry`](#interface-ProcessEntry) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/outsideWriters.ts:11-18` |
| [`ServiceIdentity`](#interface-ServiceIdentity) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/outsideWriters.ts:30` |
| [`piArgumentsOf`](#interface-piArgumentsOf) | function | ×0 | ×0 | Pi's own arguments, `null` when `argv` runs no Pi. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:48-53` |

<a id="interface-PROCESS_DIRECTORY"></a>

**`PROCESS_DIRECTORY`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:32` · constant · ×1 files · ×1 uses

```ts
export const PROCESS_DIRECTORY
```

<a id="interface-SessionFacts"></a>

**`SessionFacts`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:20-28` · type · ×1 files · ×1 uses

```ts
export type SessionFacts
```

<a id="interface-listProcesses"></a>

**`listProcesses`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:119-139` · function · ×1 files · ×1 uses

```ts
export async function listProcesses(
  piCommand: readonly string[],
  processDirectory = PROCESS_DIRECTORY,
): Promise<ProcessEntry[]>
```

The running Pi processes and their ancestors.

<a id="interface-outsideWriterOf"></a>

**`outsideWriterOf`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:55-69` · function · ×1 files · ×1 uses

```ts
export function outsideWriterOf(
  session: SessionFacts,
  processes: readonly ProcessEntry[],
  service: ServiceIdentity,
): ProcessEntry | null
```

<a id="interface-ProcessEntry"></a>

**`ProcessEntry`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:11-18` · type · ×0 files · ×0 uses

```ts
export type ProcessEntry
```

<a id="interface-ServiceIdentity"></a>

**`ServiceIdentity`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:30` · type · ×0 files · ×0 uses

```ts
export type ServiceIdentity
```

<a id="interface-piArgumentsOf"></a>

**`piArgumentsOf`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:48-53` · function · ×0 files · ×0 uses

```ts
export function piArgumentsOf(argv: readonly string[], piCommand: readonly string[]): string[] | null
```

Pi's own arguments, `null` when `argv` runs no Pi.
