# `packages/harness-bridge/src/pi/service/outsideWriters.ts`

Which Pi process outside the service holds a session (contract `pi-open-elsewhere`): the decision behind the `conflict`…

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
