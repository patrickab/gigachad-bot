# `src/pi/service/outsideWriters.ts`

Linux /proc heuristic deciding whether a Pi process outside the service holds a session (the open_elsewhere refusal).

Pi leaves no lock or trace on a session file, so this estimates from running processes: argv naming a session counts for that session only; an rpc-mode Pi counts only for the session it created (same cwd, header timestamp within 30 s after its start); any other Pi (terminal) counts for a session in its cwd whose file was last written by another writer after the process started. Pure decision plus a /proc reader.

Consumes:
- /proc/<pid>/stat, cmdline, cwd and /proc/uptime
- ServiceIdentity (service pid, piCommand)

Provides:
- outsideWriterOf, piArgumentsOf, listProcesses, ProcessEntry, SessionFacts

Invariants:
- Linux only; nothing cached between checks
- Missed: a terminal that opened the session via picker/--resume/--continue and has not written yet; refused although idle: a still-open terminal in the same cwd that wrote last
- A pi process is one whose argv starts with piCommand or whose program basename is `pi`

Facts:
- Start-time tolerance 1 s, creation window 30 s, USER_HZ 100

## Directory

- [`src/pi/service/`](../service.md)

## Imported by

- [`src/pi/service/writerLock.ts`](writerLock.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFacts`](#interface-SessionFacts) | type | ×1 | ×1 | What the decision needs to know of a session and its file. | `src/pi/service/outsideWriters.ts:30-41` |
| [`listProcesses`](#interface-listProcesses) | function | ×1 | ×1 | Every running process from `/proc`, with the cwd of those running Pi. | `src/pi/service/outsideWriters.ts:132-138` |
| [`outsideWriterOf`](#interface-outsideWriterOf) | function | ×1 | ×1 | The Pi process outside the service that holds `session`, `null` when none does. | `src/pi/service/outsideWriters.ts:67-81` |
| [`ProcessEntry`](#interface-ProcessEntry) | type | ×0 | ×0 | A running process as the decision needs it; `cwd` is read only for Pi processes, `null` otherwise. | `src/pi/service/outsideWriters.ts:20-27` |
| [`ServiceIdentity`](#interface-ServiceIdentity) | type | ×0 | ×0 | Who is asking: the service's own process and the command it runs Pi with. | `src/pi/service/outsideWriters.ts:44` |
| [`piArgumentsOf`](#interface-piArgumentsOf) | function | ×0 | ×0 | Pi's own arguments when `argv` runs Pi, `null` when it is no Pi process. | `src/pi/service/outsideWriters.ts:59-64` |

<a id="interface-SessionFacts"></a>

**`SessionFacts`** · `src/pi/service/outsideWriters.ts:30-41` · type · ×1 files · ×1 uses

```ts
export type SessionFacts
```

What the decision needs to know of a session and its file.

<a id="interface-listProcesses"></a>

**`listProcesses`** · `src/pi/service/outsideWriters.ts:132-138` · function · ×1 files · ×1 uses

```ts
export async function listProcesses(piCommand: readonly string[]): Promise<ProcessEntry[]>
```

Every running process from `/proc`, with the cwd of those running Pi.

<a id="interface-outsideWriterOf"></a>

**`outsideWriterOf`** · `src/pi/service/outsideWriters.ts:67-81` · function · ×1 files · ×1 uses

```ts
export function outsideWriterOf(
  session: SessionFacts,
  processes: readonly ProcessEntry[],
  service: ServiceIdentity,
): ProcessEntry | null
```

The Pi process outside the service that holds `session`, `null` when none does.

<a id="interface-ProcessEntry"></a>

**`ProcessEntry`** · `src/pi/service/outsideWriters.ts:20-27` · type · ×0 files · ×0 uses

```ts
export type ProcessEntry
```

A running process as the decision needs it; `cwd` is read only for Pi processes, `null` otherwise.

<a id="interface-ServiceIdentity"></a>

**`ServiceIdentity`** · `src/pi/service/outsideWriters.ts:44` · type · ×0 files · ×0 uses

```ts
export type ServiceIdentity
```

Who is asking: the service's own process and the command it runs Pi with.

<a id="interface-piArgumentsOf"></a>

**`piArgumentsOf`** · `src/pi/service/outsideWriters.ts:59-64` · function · ×0 files · ×0 uses

```ts
export function piArgumentsOf(argv: readonly string[], piCommand: readonly string[]): string[] | null
```

Pi's own arguments when `argv` runs Pi, `null` when it is no Pi process.
