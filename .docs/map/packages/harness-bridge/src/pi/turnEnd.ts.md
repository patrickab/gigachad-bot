# `packages/harness-bridge/src/pi/turnEnd.ts`

The one rule for how a turn of a Pi conversation ended.

Provides:
- One reading of turn progress, shared by the catalogue listing and the transcript

Invariants:
- The progress is plain JSON data, since the catalogue stores it in its index: changing its shape needs a higher index version

Facts:
- Precedence: interrupted, then stopped after a step, then the last answer; without an answer a turn-handled record ends it, else it is open
- After a prune request the answer before it stays the end, until a steer, or an injected context in a turn not stopped

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](catalogue.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnEvent`](#interface-TurnEvent) | type | ×2 | ×2 |  | `packages/harness-bridge/src/pi/turnEnd.ts:14-22` |
| [`TurnProgress`](#interface-TurnProgress) | type | ×2 | ×3 | What is known of a turn so far, as plain JSON data; `Answer` is what the reader keeps of an assistant message. | `packages/harness-bridge/src/pi/turnEnd.ts:4-12` |
| [`newTurnProgress`](#interface-newTurnProgress) | function | ×2 | ×4 |  | `packages/harness-bridge/src/pi/turnEnd.ts:27-35` |
| [`progressAfter`](#interface-progressAfter) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/turnEnd.ts:37-57` |
| [`turnEndOf`](#interface-turnEndOf) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/turnEnd.ts:59-73` |
| [`TurnEnd`](#interface-TurnEnd) | type | ×1 | ×1 | `open`: the turn has no end yet. | `packages/harness-bridge/src/pi/turnEnd.ts:25` |

<a id="interface-TurnEvent"></a>

**`TurnEvent`** · `packages/harness-bridge/src/pi/turnEnd.ts:14-22` · type · ×2 files · ×2 uses

```ts
export type TurnEvent<Answer>
```

<a id="interface-TurnProgress"></a>

**`TurnProgress`** · `packages/harness-bridge/src/pi/turnEnd.ts:4-12` · type · ×2 files · ×3 uses

```ts
export type TurnProgress<Answer>
```

What is known of a turn so far, as plain JSON data; `Answer` is what the reader keeps of an assistant message.

<a id="interface-newTurnProgress"></a>

**`newTurnProgress`** · `packages/harness-bridge/src/pi/turnEnd.ts:27-35` · function · ×2 files · ×4 uses

```ts
export function newTurnProgress(): TurnProgress<never>
```

<a id="interface-progressAfter"></a>

**`progressAfter`** · `packages/harness-bridge/src/pi/turnEnd.ts:37-57` · function · ×2 files · ×2 uses

```ts
export function progressAfter<Answer>(turn: TurnProgress<Answer>, event: TurnEvent<Answer>): TurnProgress<Answer>
```

<a id="interface-turnEndOf"></a>

**`turnEndOf`** · `packages/harness-bridge/src/pi/turnEnd.ts:59-73` · function · ×2 files · ×2 uses

```ts
export function turnEndOf(turn: TurnProgress<{ stopReason: string }>): TurnEnd
```

<a id="interface-TurnEnd"></a>

**`TurnEnd`** · `packages/harness-bridge/src/pi/turnEnd.ts:25` · type · ×1 files · ×1 uses

```ts
export type TurnEnd
```

`open`: the turn has no end yet.
