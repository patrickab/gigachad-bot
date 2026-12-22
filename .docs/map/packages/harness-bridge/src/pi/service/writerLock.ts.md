# `packages/harness-bridge/src/pi/service/writerLock.ts`

The per-session writer lock of the Pi service: every write to a session file (Pi's own turns and the engine's…

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/service/outsideWriters.ts`](outsideWriters.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionOnDisk`](#interface-SessionOnDisk) | type | ×1 | ×1 | A session whose file exists, as the catalogue lists it: its id, file, header `cwd` and header timestamp. | `packages/harness-bridge/src/pi/service/writerLock.ts:23` |
| [`SessionWriterLocks`](#interface-SessionWriterLocks) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/writerLock.ts:25-107` |

<a id="interface-SessionOnDisk"></a>

**`SessionOnDisk`** · `packages/harness-bridge/src/pi/service/writerLock.ts:23` · type · ×1 files · ×1 uses

```ts
export type SessionOnDisk
```

A session whose file exists, as the catalogue lists it: its id, file, header `cwd` and header timestamp.

<a id="interface-SessionWriterLocks"></a>

**`SessionWriterLocks`** · `packages/harness-bridge/src/pi/service/writerLock.ts:25-107` · class · ×1 files · ×2 uses

```ts
export class SessionWriterLocks
```
