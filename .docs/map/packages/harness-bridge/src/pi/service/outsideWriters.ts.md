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
- The service's own Pi processes never count: they are recognised as its descendants, so the process list must hold the ancestors of every Pi, also those that run no Pi
- A session whose file does not exist is held by nobody
- No process data is cached: an exec changes a command line under the same pid and start time
- Command lines are read whole: the session's name can stand at the end of a long one

State:
- One read buffer for the whole module, reused by every read and grown to the longest file; safe because each read is decoded synchronously before the next

Facts:
- The process list holds Pi processes and their ancestors only, not every running process
- Reads are synchronous to save CPU and yield to the event loop after every 100 processes, because session events stream on the same loop
- It is a heuristic: a terminal Pi whose command line names no session counts only once the file was written from outside after that Pi started
- A Pi whose command line names a session holds that session only, even one in the same folder
- A Pi in RPC mode that names no session holds only the one created within 30 seconds of its start
- Start times are derived from the uptime, so a changed wall clock shifts them; one second of tolerance is allowed
- Processes that vanish or cannot be read are skipped, so another user's Pi is not seen

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/writerLock.ts`](writerLock.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PROCESS_DIRECTORY`](#interface-PROCESS_DIRECTORY) | constant | ×1 | ×1 | Where Linux shows the running processes. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:53` |
| [`SessionFacts`](#interface-SessionFacts) | type | ×1 | ×1 | What the decision needs to know of a session and its file. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:36-47` |
| [`listProcesses`](#interface-listProcesses) | function | ×1 | ×1 | The running Pi processes from `/proc` (`processDirectory`), then those of their ancestors that run no Pi. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:147-169` |
| [`outsideWriterOf`](#interface-outsideWriterOf) | function | ×1 | ×1 | The Pi process outside the service that holds `session`, `null` when none does. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:82-96` |
| [`ProcessEntry`](#interface-ProcessEntry) | type | ×0 | ×0 | A running process as the decision needs it; `cwd` is read only for Pi processes, `null` otherwise. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:26-33` |
| [`ServiceIdentity`](#interface-ServiceIdentity) | type | ×0 | ×0 | Who is asking: the service's own process and the command it runs Pi with. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:50` |
| [`piArgumentsOf`](#interface-piArgumentsOf) | function | ×0 | ×0 | Pi's own arguments when `argv` runs Pi, `null` when it is no Pi process. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:74-79` |

<a id="interface-PROCESS_DIRECTORY"></a>

**`PROCESS_DIRECTORY`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:53` · constant · ×1 files · ×1 uses

```ts
export const PROCESS_DIRECTORY
```

Where Linux shows the running processes.

<a id="interface-SessionFacts"></a>

**`SessionFacts`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:36-47` · type · ×1 files · ×1 uses

```ts
export type SessionFacts
```

What the decision needs to know of a session and its file.

<a id="interface-listProcesses"></a>

**`listProcesses`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:147-169` · function · ×1 files · ×1 uses

```ts
export async function listProcesses(
  piCommand: readonly string[],
  processDirectory = PROCESS_DIRECTORY,
): Promise<ProcessEntry[]>
```

The running Pi processes from `/proc` (`processDirectory`), then those of their ancestors that run no Pi.

<a id="interface-outsideWriterOf"></a>

**`outsideWriterOf`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:82-96` · function · ×1 files · ×1 uses

```ts
export function outsideWriterOf(
  session: SessionFacts,
  processes: readonly ProcessEntry[],
  service: ServiceIdentity,
): ProcessEntry | null
```

The Pi process outside the service that holds `session`, `null` when none does.

<a id="interface-ProcessEntry"></a>

**`ProcessEntry`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:26-33` · type · ×0 files · ×0 uses

```ts
export type ProcessEntry
```

A running process as the decision needs it; `cwd` is read only for Pi processes, `null` otherwise.

<a id="interface-ServiceIdentity"></a>

**`ServiceIdentity`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:50` · type · ×0 files · ×0 uses

```ts
export type ServiceIdentity
```

Who is asking: the service's own process and the command it runs Pi with.

<a id="interface-piArgumentsOf"></a>

**`piArgumentsOf`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:74-79` · function · ×0 files · ×0 uses

```ts
export function piArgumentsOf(argv: readonly string[], piCommand: readonly string[]): string[] | null
```

Pi's own arguments when `argv` runs Pi, `null` when it is no Pi process.
