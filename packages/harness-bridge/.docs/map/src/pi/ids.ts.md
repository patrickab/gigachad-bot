# `src/pi/ids.ts`

Encodes and decodes the engine's TurnId, CheckpointId, transcript item ids and ImageId.

All ids are the engine's own JSON-array strings; none depends on a Pi entry id, so a streamed message and its stored entry get the same item id. A string the functions did not make rejects not_found.

Consumes:
- crypto.randomUUID for new turn keys

Provides:
- newTurnKey, encode/decodeTurnId, sessionOfTurn, encode/decodeCheckpointId, messageItemId, blockItemId, nestedCallItemId, nestedResultItemId, encode/decodeImageId

Invariants:
- TurnId = JSON [sessionId, turnKey]; CheckpointId = JSON ["checkpoint", sessionId, turnKey]; ImageId = JSON [sessionId, itemId, imageIndex]
- an ImageId names its session, so no index finds its file
- nested call item ids `<turnKey>/call:<callId>` / `<turnKey>/result:<callId>` never clash with message or block ids, whose second segment is a number
- no code parses item ids back

## Directory

- [`src/pi/`](../pi.md)

## Imported by

- [`src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`src/pi/service/dialogs.ts`](service/dialogs.ts.md)
- [`src/pi/service/images.ts`](service/images.ts.md)
- [`src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`src/pi/service/lifecycle.ts`](service/lifecycle.ts.md)
- [`src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)
- [`src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`encodeTurnId`](#interface-encodeTurnId) | function | ×8 | ×11 |  | `src/pi/ids.ts:30-32` |
| [`decodeTurnId`](#interface-decodeTurnId) | function | ×4 | ×6 |  | `src/pi/ids.ts:34-39` |
| [`newTurnKey`](#interface-newTurnKey) | function | ×3 | ×4 | A key for a turn the engine starts, chosen before the turn runs. | `src/pi/ids.ts:26-28` |
| [`decodeImageId`](#interface-decodeImageId) | function | ×2 | ×2 |  | `src/pi/ids.ts:84-94` |
| [`blockItemId`](#interface-blockItemId) | function | ×1 | ×1 |  | `src/pi/ids.ts:66-68` |
| [`decodeCheckpointId`](#interface-decodeCheckpointId) | function | ×1 | ×1 |  | `src/pi/ids.ts:50-60` |
| [`encodeCheckpointId`](#interface-encodeCheckpointId) | function | ×1 | ×1 |  | `src/pi/ids.ts:46-48` |
| [`encodeImageId`](#interface-encodeImageId) | function | ×1 | ×2 |  | `src/pi/ids.ts:80-82` |
| [`messageItemId`](#interface-messageItemId) | function | ×1 | ×4 |  | `src/pi/ids.ts:62-64` |
| [`nestedCallItemId`](#interface-nestedCallItemId) | function | ×1 | ×1 | The `tool_call` item id of a call a tool made. | `src/pi/ids.ts:71-73` |
| [`nestedResultItemId`](#interface-nestedResultItemId) | function | ×1 | ×1 | The `tool_result` item id of a call a tool made. | `src/pi/ids.ts:76-78` |
| [`CheckpointReference`](#interface-CheckpointReference) | type | ×0 | ×0 | `key`: the key of the turn the checkpoint lies after. | `src/pi/ids.ts:19` |
| [`ImageReference`](#interface-ImageReference) | type | ×0 | ×0 |  | `src/pi/ids.ts:21` |
| [`TurnReference`](#interface-TurnReference) | type | ×0 | ×0 |  | `src/pi/ids.ts:17` |
| [`sessionOfTurn`](#interface-sessionOfTurn) | function | ×0 | ×0 | The session a turn belongs to, without reading any file. | `src/pi/ids.ts:42-44` |

<a id="interface-encodeTurnId"></a>

**`encodeTurnId`** · `src/pi/ids.ts:30-32` · function · ×8 files · ×11 uses

```ts
export function encodeTurnId(session: SessionId, key: string): TurnId
```

<a id="interface-decodeTurnId"></a>

**`decodeTurnId`** · `src/pi/ids.ts:34-39` · function · ×4 files · ×6 uses

```ts
export function decodeTurnId(turn: TurnId): TurnReference
```

<a id="interface-newTurnKey"></a>

**`newTurnKey`** · `src/pi/ids.ts:26-28` · function · ×3 files · ×4 uses

```ts
export function newTurnKey(): string
```

A key for a turn the engine starts, chosen before the turn runs.

<a id="interface-decodeImageId"></a>

**`decodeImageId`** · `src/pi/ids.ts:84-94` · function · ×2 files · ×2 uses

```ts
export function decodeImageId(image: ImageId): ImageReference
```

<a id="interface-blockItemId"></a>

**`blockItemId`** · `src/pi/ids.ts:66-68` · function · ×1 files · ×1 uses

```ts
export function blockItemId(turnKey: string, position: number, block: number): string
```

<a id="interface-decodeCheckpointId"></a>

**`decodeCheckpointId`** · `src/pi/ids.ts:50-60` · function · ×1 files · ×1 uses

```ts
export function decodeCheckpointId(checkpoint: CheckpointId): CheckpointReference
```

<a id="interface-encodeCheckpointId"></a>

**`encodeCheckpointId`** · `src/pi/ids.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function encodeCheckpointId(session: SessionId, turnKey: string): CheckpointId
```

<a id="interface-encodeImageId"></a>

**`encodeImageId`** · `src/pi/ids.ts:80-82` · function · ×1 files · ×2 uses

```ts
export function encodeImageId(session: SessionId, itemId: string, imageIndex: number): ImageId
```

<a id="interface-messageItemId"></a>

**`messageItemId`** · `src/pi/ids.ts:62-64` · function · ×1 files · ×4 uses

```ts
export function messageItemId(turnKey: string, position: number): string
```

<a id="interface-nestedCallItemId"></a>

**`nestedCallItemId`** · `src/pi/ids.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function nestedCallItemId(turnKey: string, callId: string): string
```

The `tool_call` item id of a call a tool made.

<a id="interface-nestedResultItemId"></a>

**`nestedResultItemId`** · `src/pi/ids.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function nestedResultItemId(turnKey: string, callId: string): string
```

The `tool_result` item id of a call a tool made.

<a id="interface-CheckpointReference"></a>

**`CheckpointReference`** · `src/pi/ids.ts:19` · type · ×0 files · ×0 uses

```ts
export type CheckpointReference
```

`key`: the key of the turn the checkpoint lies after.

<a id="interface-ImageReference"></a>

**`ImageReference`** · `src/pi/ids.ts:21` · type · ×0 files · ×0 uses

```ts
export type ImageReference
```

<a id="interface-TurnReference"></a>

**`TurnReference`** · `src/pi/ids.ts:17` · type · ×0 files · ×0 uses

```ts
export type TurnReference
```

<a id="interface-sessionOfTurn"></a>

**`sessionOfTurn`** · `src/pi/ids.ts:42-44` · function · ×0 files · ×0 uses

```ts
export function sessionOfTurn(turn: TurnId): SessionId
```

The session a turn belongs to, without reading any file.
