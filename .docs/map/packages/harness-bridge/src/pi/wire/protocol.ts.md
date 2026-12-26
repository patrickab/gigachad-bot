# `packages/harness-bridge/src/pi/wire/protocol.ts`

The wire between a Pi service and its clients: one JSON frame per line over the service's unix socket.

## Directory

- [`packages/harness-bridge/src/pi/wire/`](../wire.md)

## Imported by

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
| [`ServiceMethod`](#interface-ServiceMethod) | type | ×5 | ×11 | The name of a service method; its type carries the method's input and output, which no value holds. | `packages/harness-bridge/src/pi/wire/protocol.ts:27` |
| [`LineSplitter`](#interface-LineSplitter) | class | ×3 | ×3 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:127-136` |
| [`CORE_METHODS`](#interface-CORE_METHODS) | constant | ×2 | ×6 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:40-46` |
| [`ClientFrame`](#interface-ClientFrame) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:69-72` |
| [`EventScope`](#interface-EventScope) | type | ×2 | ×13 | Which events a subscription gets: one session's, or the all-scope events of every session (`service/eventLog.ts`). | `packages/harness-bridge/src/pi/wire/protocol.ts:22` |
| [`ServiceFrame`](#interface-ServiceFrame) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:74-77` |
| [`decodeFrameOrNull`](#interface-decodeFrameOrNull) | function | ×2 | ×2 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:86-93` |
| [`encodeFrame`](#interface-encodeFrame) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:81-83` |
| [`PROTOCOL_VERSION`](#interface-PROTOCOL_VERSION) | constant | ×1 | ×1 | Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new… | `packages/harness-bridge/src/pi/wire/protocol.ts:38` |
| [`ServiceInfo`](#interface-ServiceInfo) | type | ×1 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:48-58` |
| [`decodeEngineError`](#interface-decodeEngineError) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:117-121` |
| [`encodeEngineError`](#interface-encodeEngineError) | function | ×1 | ×2 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:112-115` |
| [`serviceMethod`](#interface-serviceMethod) | function | ×1 | ×53 | Declares the method `name`; one without an input takes `null`, one without an output answers `void`. | `packages/harness-bridge/src/pi/wire/protocol.ts:30-32` |
| [`EncodedEngineError`](#interface-EncodedEngineError) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:60-67` |

<a id="interface-ServiceMethod"></a>

**`ServiceMethod`** · `packages/harness-bridge/src/pi/wire/protocol.ts:27` · type · ×5 files · ×11 uses

```ts
export type ServiceMethod<Input, Output>
```

The name of a service method; its type carries the method's input and output, which no value holds.

<a id="interface-LineSplitter"></a>

**`LineSplitter`** · `packages/harness-bridge/src/pi/wire/protocol.ts:127-136` · class · ×3 files · ×3 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.
- Only the new chunk is searched: searching the held part again would cost the square of a line's length

<a id="interface-CORE_METHODS"></a>

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/wire/protocol.ts:40-46` · constant · ×2 files · ×6 uses

```ts
export const CORE_METHODS
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:69-72` · type · ×2 files · ×4 uses

```ts
export type ClientFrame
```

<a id="interface-EventScope"></a>

**`EventScope`** · `packages/harness-bridge/src/pi/wire/protocol.ts:22` · type · ×2 files · ×13 uses

```ts
export type EventScope
```

Which events a subscription gets: one session's, or the all-scope events of every session (`service/eventLog.ts`).

<a id="interface-ServiceFrame"></a>

**`ServiceFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:74-77` · type · ×2 files · ×3 uses

```ts
export type ServiceFrame
```

<a id="interface-decodeFrameOrNull"></a>

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/wire/protocol.ts:86-93` · function · ×2 files · ×2 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

<a id="interface-encodeFrame"></a>

**`encodeFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:81-83` · function · ×2 files · ×2 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

<a id="interface-PROTOCOL_VERSION"></a>

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/wire/protocol.ts:38` · constant · ×1 files · ×1 uses

```ts
export const PROTOCOL_VERSION
```

Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new
method needs no raise.

<a id="interface-ServiceInfo"></a>

**`ServiceInfo`** · `packages/harness-bridge/src/pi/wire/protocol.ts:48-58` · type · ×1 files · ×3 uses

```ts
export type ServiceInfo
```

<a id="interface-decodeEngineError"></a>

**`decodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:117-121` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

<a id="interface-encodeEngineError"></a>

**`encodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:112-115` · function · ×1 files · ×2 uses

```ts
export function encodeEngineError(error: EngineError): EncodedEngineError
```

<a id="interface-serviceMethod"></a>

**`serviceMethod`** · `packages/harness-bridge/src/pi/wire/protocol.ts:30-32` · function · ×1 files · ×53 uses

```ts
export function serviceMethod<Input, Output>(name: string): ServiceMethod<Input, Output>
```

Declares the method `name`; one without an input takes `null`, one without an output answers `void`.

<a id="interface-EncodedEngineError"></a>

**`EncodedEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:60-67` · type · ×0 files · ×0 uses

```ts
export type EncodedEngineError
```
