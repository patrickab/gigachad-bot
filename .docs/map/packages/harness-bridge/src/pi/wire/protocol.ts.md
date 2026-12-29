# `packages/harness-bridge/src/pi/wire/protocol.ts`

Defines the message format between the background Pi service and its clients: one JSON frame per line on a socket.

Consumes:
- The engine contract's error, capability, cursor and id types

Provides:
- Call, subscribe, unsubscribe, result, failure and event frames, with `EngineError` carried whole and byte arrays as tagged base64
- The core methods by which a client recognises, replaces and stops a service
- The protocol version by which a client tells whether it or the service is too old
- A line splitter for the incoming stream

Invariants:
- The core methods never change shape: clients of any version replace an older service through them
- Removing a method or changing its shape or the events of a scope raises `PROTOCOL_VERSION`; a new method needs no raise
- A `Set` or `Map` is refused on the wire

Facts:
- A field an older service does not send (`sessionsDir`, `sourceFingerprint`) must stay optional for the client: a busy older service is used as it is
- Any `Uint8Array`, a `Buffer` included, arrives as a plain `Uint8Array`
- Frames are revived only when the line contains the bytes tag
- A line that is no JSON decodes as `null`; empty lines are skipped

## Directory

- [`packages/harness-bridge/src/pi/wire/`](../wire.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../../../agent-factory/scripts/measure-looks.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](../runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/eventLog.ts`](../service/eventLog.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](../service/main.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](../service/server.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](operations.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LineSplitter`](#interface-LineSplitter) | class | ×4 | ×4 | Splits a stream of text chunks into its lines, holding a partial last one until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:117-127` |
| [`ServiceMethod`](#interface-ServiceMethod) | type | ×4 | ×9 | The name of a service method; its type carries the method's input and output, which no value holds. | `packages/harness-bridge/src/pi/wire/protocol.ts:19` |
| [`CORE_METHODS`](#interface-CORE_METHODS) | constant | ×3 | ×7 | Never change their shape: clients of any version replace an older service through them. | `packages/harness-bridge/src/pi/wire/protocol.ts:33-39` |
| [`ClientFrame`](#interface-ClientFrame) | type | ×3 | ×5 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:62-65` |
| [`decodeFrameOrNull`](#interface-decodeFrameOrNull) | function | ×3 | ×3 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:79-86` |
| [`encodeFrame`](#interface-encodeFrame) | function | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:74-76` |
| [`EventScope`](#interface-EventScope) | type | ×2 | ×13 | One session's events, or the all-scope events of every session. | `packages/harness-bridge/src/pi/wire/protocol.ts:14` |
| [`PROTOCOL_VERSION`](#interface-PROTOCOL_VERSION) | constant | ×2 | ×2 | Raised when a method is removed or its shape or the events of a scope change; a new method needs no raise. By it a… | `packages/harness-bridge/src/pi/wire/protocol.ts:30` |
| [`ServiceFrame`](#interface-ServiceFrame) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:67-70` |
| [`ServiceInfo`](#interface-ServiceInfo) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:41-51` |
| [`decodeEngineError`](#interface-decodeEngineError) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:110-114` |
| [`encodeEngineError`](#interface-encodeEngineError) | function | ×1 | ×2 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:105-108` |
| [`serviceMethod`](#interface-serviceMethod) | function | ×1 | ×48 | Declares the method `name`; one without an input takes `null`, one without an output answers `void`. | `packages/harness-bridge/src/pi/wire/protocol.ts:22-24` |
| [`EncodedEngineError`](#interface-EncodedEngineError) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:53-60` |

<a id="interface-LineSplitter"></a>

**`LineSplitter`** · `packages/harness-bridge/src/pi/wire/protocol.ts:117-127` · class · ×4 files · ×4 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into its lines, holding a partial last one until its end arrives.

<a id="interface-ServiceMethod"></a>

**`ServiceMethod`** · `packages/harness-bridge/src/pi/wire/protocol.ts:19` · type · ×4 files · ×9 uses

```ts
export type ServiceMethod<Input, Output>
```

The name of a service method; its type carries the method's input and output, which no value holds.

<a id="interface-CORE_METHODS"></a>

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/wire/protocol.ts:33-39` · constant · ×3 files · ×7 uses

```ts
export const CORE_METHODS
```

Never change their shape: clients of any version replace an older service through them.

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:62-65` · type · ×3 files · ×5 uses

```ts
export type ClientFrame
```

<a id="interface-decodeFrameOrNull"></a>

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/wire/protocol.ts:79-86` · function · ×3 files · ×3 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

<a id="interface-encodeFrame"></a>

**`encodeFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:74-76` · function · ×3 files · ×3 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

<a id="interface-EventScope"></a>

**`EventScope`** · `packages/harness-bridge/src/pi/wire/protocol.ts:14` · type · ×2 files · ×13 uses

```ts
export type EventScope
```

One session's events, or the all-scope events of every session.

<a id="interface-PROTOCOL_VERSION"></a>

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/wire/protocol.ts:30` · constant · ×2 files · ×2 uses

```ts
export const PROTOCOL_VERSION
```

Raised when a method is removed or its shape or the events of a scope change; a new method needs no raise. By it a
client that misses a method knows whether the service or itself is too old.

<a id="interface-ServiceFrame"></a>

**`ServiceFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:67-70` · type · ×2 files · ×3 uses

```ts
export type ServiceFrame
```

<a id="interface-ServiceInfo"></a>

**`ServiceInfo`** · `packages/harness-bridge/src/pi/wire/protocol.ts:41-51` · type · ×2 files · ×4 uses

```ts
export type ServiceInfo
```

<a id="interface-decodeEngineError"></a>

**`decodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:110-114` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

<a id="interface-encodeEngineError"></a>

**`encodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:105-108` · function · ×1 files · ×2 uses

```ts
export function encodeEngineError(error: EngineError): EncodedEngineError
```

<a id="interface-serviceMethod"></a>

**`serviceMethod`** · `packages/harness-bridge/src/pi/wire/protocol.ts:22-24` · function · ×1 files · ×48 uses

```ts
export function serviceMethod<Input, Output>(name: string): ServiceMethod<Input, Output>
```

Declares the method `name`; one without an input takes `null`, one without an output answers `void`.

<a id="interface-EncodedEngineError"></a>

**`EncodedEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:53-60` · type · ×0 files · ×0 uses

```ts
export type EncodedEngineError
```
