# `packages/harness-bridge/src/pi/ids.ts`

Encodes and decodes the Pi engine's ids for turns, checkpoints and images, and makes the ids of message items.

Turn, checkpoint and image ids carry their session inside them, so no index is needed to find what they name. Live streaming and later reading of the session file must give the same item ids, which is why those count positions instead of using Pi's own entry ids.

Provides:
- Turn, checkpoint and image ids that name their session
- Item ids that are equal for streamed and stored messages
- A `not_found` rejection for a turn, checkpoint or image id that does not have the form these functions give it

Invariants:
- An item's position never comes from a Pi entry id, since a streamed message has none yet

Facts:
- An engine-started turn has a UUID as key, so it never collides with Pi's 8-hex entry ids; a terminal Pi's turn has its user message's entry id
- Calls made by a tool while it ran get `call:` and `result:` ids without a position, so they cannot clash with message ids
- The folds of a record after its first append `#fold-<n>` to an item id; that suffix is made in the context edit mapping, not here

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](service/dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/images.ts`](service/images.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](service/lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](service/stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`encodeTurnId`](#interface-encodeTurnId) | function | ×10 | ×14 |  | `packages/harness-bridge/src/pi/ids.ts:31-33` |
| [`decodeTurnId`](#interface-decodeTurnId) | function | ×4 | ×6 |  | `packages/harness-bridge/src/pi/ids.ts:35-40` |
| [`newTurnKey`](#interface-newTurnKey) | function | ×3 | ×4 | A key for a turn the engine starts, chosen before the turn runs. | `packages/harness-bridge/src/pi/ids.ts:27-29` |
| [`decodeImageId`](#interface-decodeImageId) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/ids.ts:80-90` |
| [`blockItemId`](#interface-blockItemId) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/ids.ts:62-64` |
| [`decodeCheckpointId`](#interface-decodeCheckpointId) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/ids.ts:46-56` |
| [`encodeCheckpointId`](#interface-encodeCheckpointId) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/ids.ts:42-44` |
| [`encodeImageId`](#interface-encodeImageId) | function | ×1 | ×2 |  | `packages/harness-bridge/src/pi/ids.ts:76-78` |
| [`messageItemId`](#interface-messageItemId) | function | ×1 | ×4 |  | `packages/harness-bridge/src/pi/ids.ts:58-60` |
| [`nestedCallItemId`](#interface-nestedCallItemId) | function | ×1 | ×1 | The `tool_call` item id of a call a tool made. | `packages/harness-bridge/src/pi/ids.ts:67-69` |
| [`nestedResultItemId`](#interface-nestedResultItemId) | function | ×1 | ×1 | The `tool_result` item id of a call a tool made. | `packages/harness-bridge/src/pi/ids.ts:72-74` |
| [`CheckpointReference`](#interface-CheckpointReference) | type | ×0 | ×0 | `key`: the key of the turn the checkpoint lies after. | `packages/harness-bridge/src/pi/ids.ts:20` |
| [`ImageReference`](#interface-ImageReference) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/ids.ts:22` |
| [`TurnReference`](#interface-TurnReference) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/ids.ts:18` |

<a id="interface-encodeTurnId"></a>

**`encodeTurnId`** · `packages/harness-bridge/src/pi/ids.ts:31-33` · function · ×10 files · ×14 uses

```ts
export function encodeTurnId(session: SessionId, key: string): TurnId
```

<a id="interface-decodeTurnId"></a>

**`decodeTurnId`** · `packages/harness-bridge/src/pi/ids.ts:35-40` · function · ×4 files · ×6 uses

```ts
export function decodeTurnId(turn: TurnId): TurnReference
```

<a id="interface-newTurnKey"></a>

**`newTurnKey`** · `packages/harness-bridge/src/pi/ids.ts:27-29` · function · ×3 files · ×4 uses

```ts
export function newTurnKey(): string
```

A key for a turn the engine starts, chosen before the turn runs.

<a id="interface-decodeImageId"></a>

**`decodeImageId`** · `packages/harness-bridge/src/pi/ids.ts:80-90` · function · ×2 files · ×2 uses

```ts
export function decodeImageId(image: ImageId): ImageReference
```

<a id="interface-blockItemId"></a>

**`blockItemId`** · `packages/harness-bridge/src/pi/ids.ts:62-64` · function · ×1 files · ×1 uses

```ts
export function blockItemId(turnKey: string, position: number, block: number): string
```

<a id="interface-decodeCheckpointId"></a>

**`decodeCheckpointId`** · `packages/harness-bridge/src/pi/ids.ts:46-56` · function · ×1 files · ×1 uses

```ts
export function decodeCheckpointId(checkpoint: CheckpointId): CheckpointReference
```

<a id="interface-encodeCheckpointId"></a>

**`encodeCheckpointId`** · `packages/harness-bridge/src/pi/ids.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function encodeCheckpointId(session: SessionId, turnKey: string): CheckpointId
```

<a id="interface-encodeImageId"></a>

**`encodeImageId`** · `packages/harness-bridge/src/pi/ids.ts:76-78` · function · ×1 files · ×2 uses

```ts
export function encodeImageId(session: SessionId, itemId: string, imageIndex: number): ImageId
```

<a id="interface-messageItemId"></a>

**`messageItemId`** · `packages/harness-bridge/src/pi/ids.ts:58-60` · function · ×1 files · ×4 uses

```ts
export function messageItemId(turnKey: string, position: number): string
```

<a id="interface-nestedCallItemId"></a>

**`nestedCallItemId`** · `packages/harness-bridge/src/pi/ids.ts:67-69` · function · ×1 files · ×1 uses

```ts
export function nestedCallItemId(turnKey: string, callId: string): string
```

The `tool_call` item id of a call a tool made.

<a id="interface-nestedResultItemId"></a>

**`nestedResultItemId`** · `packages/harness-bridge/src/pi/ids.ts:72-74` · function · ×1 files · ×1 uses

```ts
export function nestedResultItemId(turnKey: string, callId: string): string
```

The `tool_result` item id of a call a tool made.

<a id="interface-CheckpointReference"></a>

**`CheckpointReference`** · `packages/harness-bridge/src/pi/ids.ts:20` · type · ×0 files · ×0 uses

```ts
export type CheckpointReference
```

`key`: the key of the turn the checkpoint lies after.

<a id="interface-ImageReference"></a>

**`ImageReference`** · `packages/harness-bridge/src/pi/ids.ts:22` · type · ×0 files · ×0 uses

```ts
export type ImageReference
```

<a id="interface-TurnReference"></a>

**`TurnReference`** · `packages/harness-bridge/src/pi/ids.ts:18` · type · ×0 files · ×0 uses

```ts
export type TurnReference
```
