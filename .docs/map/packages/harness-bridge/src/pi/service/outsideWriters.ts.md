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

Facts:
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
| [`SessionFacts`](#interface-SessionFacts) | type | ×1 | ×1 | What the decision needs to know of a session and its file. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:30-41` |
| [`listProcesses`](#interface-listProcesses) | function | ×1 | ×1 | Every running process from `/proc`, with the cwd of those running Pi. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:132-138` |
| [`outsideWriterOf`](#interface-outsideWriterOf) | function | ×1 | ×1 | The Pi process outside the service that holds `session`, `null` when none does. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:67-81` |
| [`ProcessEntry`](#interface-ProcessEntry) | type | ×0 | ×0 | A running process as the decision needs it; `cwd` is read only for Pi processes, `null` otherwise. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:20-27` |
| [`ServiceIdentity`](#interface-ServiceIdentity) | type | ×0 | ×0 | Who is asking: the service's own process and the command it runs Pi with. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:44` |
| [`piArgumentsOf`](#interface-piArgumentsOf) | function | ×0 | ×0 | Pi's own arguments when `argv` runs Pi, `null` when it is no Pi process. | `packages/harness-bridge/src/pi/service/outsideWriters.ts:59-64` |

<a id="interface-SessionFacts"></a>

**`SessionFacts`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:30-41` · type · ×1 files · ×1 uses

```ts
export type SessionFacts
```

What the decision needs to know of a session and its file.

<a id="interface-listProcesses"></a>

**`listProcesses`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:132-138` · function · ×1 files · ×1 uses

```ts
export async function listProcesses(piCommand: readonly string[]): Promise<ProcessEntry[]>
```

Every running process from `/proc`, with the cwd of those running Pi.

<a id="interface-outsideWriterOf"></a>

**`outsideWriterOf`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:67-81` · function · ×1 files · ×1 uses

```ts
export function outsideWriterOf(
  session: SessionFacts,
  processes: readonly ProcessEntry[],
  service: ServiceIdentity,
): ProcessEntry | null
```

The Pi process outside the service that holds `session`, `null` when none does.

<a id="interface-ProcessEntry"></a>

**`ProcessEntry`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:20-27` · type · ×0 files · ×0 uses

```ts
export type ProcessEntry
```

A running process as the decision needs it; `cwd` is read only for Pi processes, `null` otherwise.

<a id="interface-ServiceIdentity"></a>

**`ServiceIdentity`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:44` · type · ×0 files · ×0 uses

```ts
export type ServiceIdentity
```

Who is asking: the service's own process and the command it runs Pi with.

<a id="interface-piArgumentsOf"></a>

**`piArgumentsOf`** · `packages/harness-bridge/src/pi/service/outsideWriters.ts:59-64` · function · ×0 files · ×0 uses

```ts
export function piArgumentsOf(argv: readonly string[], piCommand: readonly string[]): string[] | null
```

Pi's own arguments when `argv` runs Pi, `null` when it is no Pi process.
