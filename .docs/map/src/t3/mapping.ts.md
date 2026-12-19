# `src/t3/mapping.ts`

Pure translation of the fork's records into contract shapes: session summaries, turn results, harnesses and the…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`encodeTurnId`](#interface-encodeTurnId) | function | ×4 | ×5 |  | `src/t3/mapping.ts:40-42` |
| [`toSessionSummary`](#interface-toSessionSummary) | function | ×4 | ×6 |  | `src/t3/mapping.ts:63-81` |
| [`turnResultOf`](#interface-turnResultOf) | function | ×2 | ×3 | The result of a run that has ended, or `undefined` while it is still active. | `src/t3/mapping.ts:84-100` |
| [`decodeTurnId`](#interface-decodeTurnId) | function | ×1 | ×1 | Rejects `not_found` for a string no `encodeTurnId` made. | `src/t3/mapping.ts:45-51` |
| [`isRunActive`](#interface-isRunActive) | function | ×1 | ×4 | A run that holds the session: running, or queued to run by itself. | `src/t3/mapping.ts:54-56` |
| [`isRunHeld`](#interface-isRunHeld) | function | ×1 | ×1 | A queued run the fork keeps from starting until someone resumes or cancels the queue. | `src/t3/mapping.ts:59-61` |
| [`toHarness`](#interface-toHarness) | function | ×1 | ×1 | A provider instance as a harness; the fork's model list carries no context window. | `src/t3/mapping.ts:103-110` |
| [`RunReference`](#interface-RunReference) | type | ×0 | ×0 |  | `src/t3/mapping.ts:38` |

<a id="interface-encodeTurnId"></a>

**`encodeTurnId`** · `src/t3/mapping.ts:40-42` · function · ×4 files · ×5 uses

```ts
export function encodeTurnId(run: RunReference): TurnId
```

<a id="interface-toSessionSummary"></a>

**`toSessionSummary`** · `src/t3/mapping.ts:63-81` · function · ×4 files · ×6 uses

```ts
export function toSessionSummary({ thread, runs }: T3ThreadProjection): SessionSummary
```

<a id="interface-turnResultOf"></a>

**`turnResultOf`** · `src/t3/mapping.ts:84-100` · function · ×2 files · ×3 uses

```ts
export function turnResultOf(run: T3Run): TurnResult | undefined
```

The result of a run that has ended, or `undefined` while it is still active.

<a id="interface-decodeTurnId"></a>

**`decodeTurnId`** · `src/t3/mapping.ts:45-51` · function · ×1 files · ×1 uses

```ts
export function decodeTurnId(turn: TurnId): RunReference
```

Rejects `not_found` for a string no `encodeTurnId` made.

<a id="interface-isRunActive"></a>

**`isRunActive`** · `src/t3/mapping.ts:54-56` · function · ×1 files · ×4 uses

```ts
export function isRunActive(run: T3Run): boolean
```

A run that holds the session: running, or queued to run by itself.

<a id="interface-isRunHeld"></a>

**`isRunHeld`** · `src/t3/mapping.ts:59-61` · function · ×1 files · ×1 uses

```ts
export function isRunHeld(run: T3Run): boolean
```

A queued run the fork keeps from starting until someone resumes or cancels the queue.

<a id="interface-toHarness"></a>

**`toHarness`** · `src/t3/mapping.ts:103-110` · function · ×1 files · ×1 uses

```ts
export function toHarness(provider: T3Provider, capabilities: ReadonlySet<Capability>): Harness
```

A provider instance as a harness; the fork's model list carries no context window.

<a id="interface-RunReference"></a>

**`RunReference`** · `src/t3/mapping.ts:38` · type · ×0 files · ×0 uses

```ts
export type RunReference
```
