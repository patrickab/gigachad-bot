# `packages/harness-bridge/src/pi/wire/protocol.ts`

Defines the message format between the background Pi service and its clients: one JSON frame per line on a socket.

Consumes:
- The engine contract's error, capability, cursor and id types

Provides:
- Call, result, failure and event frames, with `EngineError` carried whole and byte arrays as tagged base64
- The core methods by which a client recognises and replaces an older service

Invariants:
- The core methods exist in every protocol version and never change shape
- A `Set` or `Map` is refused on the wire

## Directory

- [`packages/harness-bridge/src/pi/wire/`](../wire.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../../../agent-factory/scripts/measure-looks.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](../runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/eventLog.ts`](../service/eventLog.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](../service/main.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](../service/server.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](operations.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServiceMethod`](#interface-ServiceMethod) | type | ×5 | ×11 | The name of a service method; its type carries the method's input and output, which no value holds. | `packages/harness-bridge/src/pi/wire/protocol.ts:29` |
| [`LineSplitter`](#interface-LineSplitter) | class | ×4 | ×4 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:129-138` |
| [`CORE_METHODS`](#interface-CORE_METHODS) | constant | ×3 | ×7 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:42-48` |
| [`ClientFrame`](#interface-ClientFrame) | type | ×3 | ×5 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:71-74` |
| [`decodeFrameOrNull`](#interface-decodeFrameOrNull) | function | ×3 | ×3 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:88-95` |
| [`encodeFrame`](#interface-encodeFrame) | function | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:83-85` |
| [`EventScope`](#interface-EventScope) | type | ×2 | ×13 | Which events a subscription gets: one session's, or the all-scope events of every session (`service/eventLog.ts`). | `packages/harness-bridge/src/pi/wire/protocol.ts:24` |
| [`PROTOCOL_VERSION`](#interface-PROTOCOL_VERSION) | constant | ×2 | ×2 | Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new… | `packages/harness-bridge/src/pi/wire/protocol.ts:40` |
| [`ServiceFrame`](#interface-ServiceFrame) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:76-79` |
| [`ServiceInfo`](#interface-ServiceInfo) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:50-60` |
| [`decodeEngineError`](#interface-decodeEngineError) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:119-123` |
| [`encodeEngineError`](#interface-encodeEngineError) | function | ×1 | ×2 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:114-117` |
| [`serviceMethod`](#interface-serviceMethod) | function | ×1 | ×57 | Declares the method `name`; one without an input takes `null`, one without an output answers `void`. | `packages/harness-bridge/src/pi/wire/protocol.ts:32-34` |
| [`EncodedEngineError`](#interface-EncodedEngineError) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:62-69` |

<a id="interface-ServiceMethod"></a>

**`ServiceMethod`** · `packages/harness-bridge/src/pi/wire/protocol.ts:29` · type · ×5 files · ×11 uses

```ts
export type ServiceMethod<Input, Output>
```

The name of a service method; its type carries the method's input and output, which no value holds.

<a id="interface-LineSplitter"></a>

**`LineSplitter`** · `packages/harness-bridge/src/pi/wire/protocol.ts:129-138` · class · ×4 files · ×4 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.
- Only the new chunk is searched: searching the held part again would cost the square of a line's length

<a id="interface-CORE_METHODS"></a>

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/wire/protocol.ts:42-48` · constant · ×3 files · ×7 uses

```ts
export const CORE_METHODS
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:71-74` · type · ×3 files · ×5 uses

```ts
export type ClientFrame
```

<a id="interface-decodeFrameOrNull"></a>

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/wire/protocol.ts:88-95` · function · ×3 files · ×3 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

<a id="interface-encodeFrame"></a>

**`encodeFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:83-85` · function · ×3 files · ×3 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

<a id="interface-EventScope"></a>

**`EventScope`** · `packages/harness-bridge/src/pi/wire/protocol.ts:24` · type · ×2 files · ×13 uses

```ts
export type EventScope
```

Which events a subscription gets: one session's, or the all-scope events of every session (`service/eventLog.ts`).

<a id="interface-PROTOCOL_VERSION"></a>

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/wire/protocol.ts:40` · constant · ×2 files · ×2 uses

```ts
export const PROTOCOL_VERSION
```

Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new
method needs no raise.

<a id="interface-ServiceFrame"></a>

**`ServiceFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:76-79` · type · ×2 files · ×3 uses

```ts
export type ServiceFrame
```

<a id="interface-ServiceInfo"></a>

**`ServiceInfo`** · `packages/harness-bridge/src/pi/wire/protocol.ts:50-60` · type · ×2 files · ×4 uses

```ts
export type ServiceInfo
```

<a id="interface-decodeEngineError"></a>

**`decodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:119-123` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

<a id="interface-encodeEngineError"></a>

**`encodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:114-117` · function · ×1 files · ×2 uses

```ts
export function encodeEngineError(error: EngineError): EncodedEngineError
```

<a id="interface-serviceMethod"></a>

**`serviceMethod`** · `packages/harness-bridge/src/pi/wire/protocol.ts:32-34` · function · ×1 files · ×57 uses

```ts
export function serviceMethod<Input, Output>(name: string): ServiceMethod<Input, Output>
```

Declares the method `name`; one without an input takes `null`, one without an output answers `void`.

<a id="interface-EncodedEngineError"></a>

**`EncodedEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:62-69` · type · ×0 files · ×0 uses

```ts
export type EncodedEngineError
```
