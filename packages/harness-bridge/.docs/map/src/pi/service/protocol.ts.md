# `src/pi/service/protocol.ts`

Wire format between client and service: one JSON frame per line, core method names, protocol version.

Frames: call/subscribe/unsubscribe from clients, result/failure/event from the service. Uint8Array crosses as tagged base64, Set/Map are refused. A service is 'older' when its PROTOCOL_VERSION is lower or it lacks a method the client serves.

Consumes:
- EngineError and contract types
- EventScope (eventLog.ts)

Provides:
- PROTOCOL_VERSION (3), CORE_METHODS (hello, replace, stop), SESSION_METHODS, frame types and codecs, LineSplitter (also used by piProcess.ts for Pi's stdout)

Invariants:
- A failure frame carries every EngineError field so the client rebuilds it whole
- Core methods never change shape

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/service/eventLog.ts`](eventLog.ts.md)

## Imported by

- [`src/pi/client.ts`](../client.ts.md)
- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/piProcess.ts`](../piProcess.ts.md)
- [`src/pi/service/main.ts`](main.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LineSplitter`](#interface-LineSplitter) | class | ×3 | ×3 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `src/pi/service/protocol.ts:115-123` |
| [`CORE_METHODS`](#interface-CORE_METHODS) | constant | ×2 | ×6 |  | `src/pi/service/protocol.ts:26-33` |
| [`ClientFrame`](#interface-ClientFrame) | type | ×2 | ×4 |  | `src/pi/service/protocol.ts:61-64` |
| [`PROTOCOL_VERSION`](#interface-PROTOCOL_VERSION) | constant | ×2 | ×2 | Raised with a change to an existing method's shape or to the core methods; a new method needs no raise. | `src/pi/service/protocol.ts:24` |
| [`SESSION_METHODS`](#interface-SESSION_METHODS) | constant | ×2 | ×11 | The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name. | `src/pi/service/protocol.ts:36-42` |
| [`ServiceFrame`](#interface-ServiceFrame) | type | ×2 | ×3 |  | `src/pi/service/protocol.ts:66-69` |
| [`ServiceInfo`](#interface-ServiceInfo) | type | ×2 | ×5 |  | `src/pi/service/protocol.ts:44-50` |
| [`decodeFrameOrNull`](#interface-decodeFrameOrNull) | function | ×2 | ×2 | The frame a line holds, or `null` for a line that is no JSON. | `src/pi/service/protocol.ts:78-84` |
| [`encodeFrame`](#interface-encodeFrame) | function | ×2 | ×2 |  | `src/pi/service/protocol.ts:73-75` |
| [`decodeEngineError`](#interface-decodeEngineError) | function | ×1 | ×1 |  | `src/pi/service/protocol.ts:108-112` |
| [`encodeEngineError`](#interface-encodeEngineError) | function | ×1 | ×2 |  | `src/pi/service/protocol.ts:103-106` |
| [`EncodedEngineError`](#interface-EncodedEngineError) | type | ×0 | ×0 |  | `src/pi/service/protocol.ts:52-59` |

<a id="interface-LineSplitter"></a>

**`LineSplitter`** · `src/pi/service/protocol.ts:115-123` · class · ×3 files · ×3 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.

<a id="interface-CORE_METHODS"></a>

**`CORE_METHODS`** · `src/pi/service/protocol.ts:26-33` · constant · ×2 files · ×6 uses

```ts
export const CORE_METHODS
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/pi/service/protocol.ts:61-64` · type · ×2 files · ×4 uses

```ts
export type ClientFrame
```

<a id="interface-PROTOCOL_VERSION"></a>

**`PROTOCOL_VERSION`** · `src/pi/service/protocol.ts:24` · constant · ×2 files · ×2 uses

```ts
export const PROTOCOL_VERSION
```

Raised with a change to an existing method's shape or to the core methods; a new method needs no raise.

<a id="interface-SESSION_METHODS"></a>

**`SESSION_METHODS`** · `src/pi/service/protocol.ts:36-42` · constant · ×2 files · ×11 uses

```ts
export const SESSION_METHODS
```

The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name.

<a id="interface-ServiceFrame"></a>

**`ServiceFrame`** · `src/pi/service/protocol.ts:66-69` · type · ×2 files · ×3 uses

```ts
export type ServiceFrame
```

<a id="interface-ServiceInfo"></a>

**`ServiceInfo`** · `src/pi/service/protocol.ts:44-50` · type · ×2 files · ×5 uses

```ts
export type ServiceInfo
```

<a id="interface-decodeFrameOrNull"></a>

**`decodeFrameOrNull`** · `src/pi/service/protocol.ts:78-84` · function · ×2 files · ×2 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

<a id="interface-encodeFrame"></a>

**`encodeFrame`** · `src/pi/service/protocol.ts:73-75` · function · ×2 files · ×2 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

<a id="interface-decodeEngineError"></a>

**`decodeEngineError`** · `src/pi/service/protocol.ts:108-112` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

<a id="interface-encodeEngineError"></a>

**`encodeEngineError`** · `src/pi/service/protocol.ts:103-106` · function · ×1 files · ×2 uses

```ts
export function encodeEngineError(error: EngineError): EncodedEngineError
```

<a id="interface-EncodedEngineError"></a>

**`EncodedEngineError`** · `src/pi/service/protocol.ts:52-59` · type · ×0 files · ×0 uses

```ts
export type EncodedEngineError
```
