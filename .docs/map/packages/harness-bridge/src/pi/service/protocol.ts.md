# `packages/harness-bridge/src/pi/service/protocol.ts`

The wire between a Pi service and its clients: one JSON frame per line over the service's unix socket.

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/eventLog.ts`](eventLog.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](main.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LineSplitter`](#interface-LineSplitter) | class | ×3 | ×3 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `packages/harness-bridge/src/pi/service/protocol.ts:115-123` |
| [`CORE_METHODS`](#interface-CORE_METHODS) | constant | ×2 | ×6 |  | `packages/harness-bridge/src/pi/service/protocol.ts:26-33` |
| [`ClientFrame`](#interface-ClientFrame) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/service/protocol.ts:61-64` |
| [`PROTOCOL_VERSION`](#interface-PROTOCOL_VERSION) | constant | ×2 | ×2 | Raised with a change to an existing method's shape or to the core methods; a new method needs no raise. | `packages/harness-bridge/src/pi/service/protocol.ts:24` |
| [`SESSION_METHODS`](#interface-SESSION_METHODS) | constant | ×2 | ×11 | The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name. | `packages/harness-bridge/src/pi/service/protocol.ts:36-42` |
| [`ServiceFrame`](#interface-ServiceFrame) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/service/protocol.ts:66-69` |
| [`ServiceInfo`](#interface-ServiceInfo) | type | ×2 | ×5 |  | `packages/harness-bridge/src/pi/service/protocol.ts:44-50` |
| [`decodeFrameOrNull`](#interface-decodeFrameOrNull) | function | ×2 | ×2 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/service/protocol.ts:78-84` |
| [`encodeFrame`](#interface-encodeFrame) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/service/protocol.ts:73-75` |
| [`decodeEngineError`](#interface-decodeEngineError) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/protocol.ts:108-112` |
| [`encodeEngineError`](#interface-encodeEngineError) | function | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/protocol.ts:103-106` |
| [`EncodedEngineError`](#interface-EncodedEngineError) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/protocol.ts:52-59` |

<a id="interface-LineSplitter"></a>

**`LineSplitter`** · `packages/harness-bridge/src/pi/service/protocol.ts:115-123` · class · ×3 files · ×3 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.

<a id="interface-CORE_METHODS"></a>

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/service/protocol.ts:26-33` · constant · ×2 files · ×6 uses

```ts
export const CORE_METHODS
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `packages/harness-bridge/src/pi/service/protocol.ts:61-64` · type · ×2 files · ×4 uses

```ts
export type ClientFrame
```

<a id="interface-PROTOCOL_VERSION"></a>

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/service/protocol.ts:24` · constant · ×2 files · ×2 uses

```ts
export const PROTOCOL_VERSION
```

Raised with a change to an existing method's shape or to the core methods; a new method needs no raise.

<a id="interface-SESSION_METHODS"></a>

**`SESSION_METHODS`** · `packages/harness-bridge/src/pi/service/protocol.ts:36-42` · constant · ×2 files · ×11 uses

```ts
export const SESSION_METHODS
```

The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name.

<a id="interface-ServiceFrame"></a>

**`ServiceFrame`** · `packages/harness-bridge/src/pi/service/protocol.ts:66-69` · type · ×2 files · ×3 uses

```ts
export type ServiceFrame
```

<a id="interface-ServiceInfo"></a>

**`ServiceInfo`** · `packages/harness-bridge/src/pi/service/protocol.ts:44-50` · type · ×2 files · ×5 uses

```ts
export type ServiceInfo
```

<a id="interface-decodeFrameOrNull"></a>

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/service/protocol.ts:78-84` · function · ×2 files · ×2 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

<a id="interface-encodeFrame"></a>

**`encodeFrame`** · `packages/harness-bridge/src/pi/service/protocol.ts:73-75` · function · ×2 files · ×2 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

<a id="interface-decodeEngineError"></a>

**`decodeEngineError`** · `packages/harness-bridge/src/pi/service/protocol.ts:108-112` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

<a id="interface-encodeEngineError"></a>

**`encodeEngineError`** · `packages/harness-bridge/src/pi/service/protocol.ts:103-106` · function · ×1 files · ×2 uses

```ts
export function encodeEngineError(error: EngineError): EncodedEngineError
```

<a id="interface-EncodedEngineError"></a>

**`EncodedEngineError`** · `packages/harness-bridge/src/pi/service/protocol.ts:52-59` · type · ×0 files · ×0 uses

```ts
export type EncodedEngineError
```
