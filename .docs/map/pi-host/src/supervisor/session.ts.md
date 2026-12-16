# `pi-host/src/supervisor/session.ts`

One live Pi session: a `pi --mode rpc` child, its attached clients and the state replayed on attach and resync.

## Directory

- [`pi-host/src/supervisor/`](../supervisor.md)

## Imports

- [`pi-host/src/host/entries.ts`](../host/entries.ts.md)
- [`pi-host/src/host/index.ts`](../host/index.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)
- [`pi-host/src/media.ts`](../media.ts.md)
- [`pi-host/src/supervisor/index.ts`](index.ts.md)
- [`pi-host/src/supervisor/lock.ts`](lock.ts.md)
- [`pi-host/src/supervisor/profiles.ts`](profiles.ts.md)

## Imported by

- [`pi-host/src/supervisor/host.ts`](host.ts.md)
- [`pi-host/src/supervisor/spares.ts`](spares.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveSession`](#interface-LiveSession) | class | ×2 | ×17 |  | `pi-host/src/supervisor/session.ts:121-619` |
| [`FrameSink`](#interface-FrameSink) | interface | ×1 | ×2 | Anything a frame can be sent to, a `ServerWebSocket` in production. | `pi-host/src/supervisor/session.ts:26-30` |
| [`envelope`](#interface-envelope) | function | ×1 | ×7 | Envelope frame for a session. | `pi-host/src/supervisor/session.ts:96-98` |
| [`stamp`](#interface-stamp) | function | ×1 | ×5 | Add `streamId` and `sequence` to a serialized frame (M16). A frame always ends with its object's `}`, so the fields are… | `pi-host/src/supervisor/session.ts:105-107` |
| [`LIVENESS_STATUS_KEY`](#interface-LIVENESS_STATUS_KEY) | constant | ×0 | ×0 | An extension keeps its idle session alive by setting a non-empty status under this key (M17). | `pi-host/src/supervisor/session.ts:37` |
| [`PiRecord`](#interface-PiRecord) | type | ×0 | ×0 |  | `pi-host/src/supervisor/session.ts:32` |
| [`appendAfter`](#interface-appendAfter) | function | ×0 | ×0 | Entries to append after `cursor`, given the `get_entries` tail after it: the leaf's ancestors back to the cursor.… | `pi-host/src/supervisor/session.ts:76-88` |

<a id="interface-LiveSession"></a>

**`LiveSession`** · `pi-host/src/supervisor/session.ts:121-619` · class · ×2 files · ×17 uses

```ts
export class LiveSession
```

<a id="interface-FrameSink"></a>

**`FrameSink`** · `pi-host/src/supervisor/session.ts:26-30` · interface · ×1 files · ×2 uses

```ts
export interface FrameSink
```

Anything a frame can be sent to, a `ServerWebSocket` in production.

<a id="interface-envelope"></a>

**`envelope`** · `pi-host/src/supervisor/session.ts:96-98` · function · ×1 files · ×7 uses

```ts
export function envelope(type: string, sessionId: string, fields: Record<string, unknown> = {}): string
```

Envelope frame for a session.

<a id="interface-stamp"></a>

**`stamp`** · `pi-host/src/supervisor/session.ts:105-107` · function · ×1 files · ×5 uses

```ts
export function stamp(frame: string, streamId: string | null, sequence: number): string
```

Add `streamId` and `sequence` to a serialized frame (M16). A frame always ends with its object's `}`, so the
fields are spliced in front of it and the raw Pi record inside stays untouched. `streamId` is null for errors
about no live session.

<a id="interface-LIVENESS_STATUS_KEY"></a>

**`LIVENESS_STATUS_KEY`** · `pi-host/src/supervisor/session.ts:37` · constant · ×0 files · ×0 uses

```ts
export const LIVENESS_STATUS_KEY
```

An extension keeps its idle session alive by setting a non-empty status under this key (M17).

<a id="interface-PiRecord"></a>

**`PiRecord`** · `pi-host/src/supervisor/session.ts:32` · type · ×0 files · ×0 uses

```ts
export type PiRecord
```

<a id="interface-appendAfter"></a>

**`appendAfter`** · `pi-host/src/supervisor/session.ts:76-88` · function · ×0 files · ×0 uses

```ts
export function appendAfter(cursor: string, tail: Entry[], leafId: string | null): Entry[] | undefined
```

Entries to append after `cursor`, given the `get_entries` tail after it: the leaf's ancestors back to the cursor.
Undefined when the cursor is not an ancestor of the leaf or a compaction follows it (M2 replace rule).
