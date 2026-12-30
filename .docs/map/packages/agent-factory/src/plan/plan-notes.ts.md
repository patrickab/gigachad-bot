# `packages/agent-factory/src/plan/plan-notes.ts`

Makes sure a plan's supervisor is told about the same problem only once.

The sweep of due plans and repeated landing attempts meet the same state again. Whether a note was already told is read from the wave logs that hold the notes.

Consumes:
- The events of the plan's wave logs
- The most recently ended wave of the plan, which takes a new note

Provides:
- Writes a plan failure note unless a wave already carries it; writes nothing without an ended wave
- The text of a store's failed landing and the check whether one was noted since a time
- The text of a landing refused because the plan has no commit message, which names the record and the fields to write

Invariants:
- A note is recognised by its writer and the beginning of its text

Facts:
- Rewording the beginning of a note tells every running plan once more

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noteFailureOnce`](#interface-noteFailureOnce) | function | ×4 | ×5 | Tells the supervisor `beginning` followed by `rest` on the most recently ended of `waves`, as a failure of the plan,… | `packages/agent-factory/src/plan/plan-notes.ts:25-29` |
| [`isNoted`](#interface-isNoted) | function | ×2 | ×2 | Whether one of `waves` carries the note, written at `since` or later. | `packages/agent-factory/src/plan/plan-notes.ts:17-19` |
| [`missingMessageText`](#interface-missingMessageText) | function | ×2 | ×2 | What a landing refused for want of the plan's commit message says, to its caller and once to the supervisor. | `packages/agent-factory/src/plan/plan-notes.ts:40-42` |
| [`isLandingFailureNoted`](#interface-isLandingFailureNoted) | function | ×1 | ×1 | Whether one of the plan's `waves` carries a `landingFailureText` of any of its stores, written at `since` or later. | `packages/agent-factory/src/plan/plan-notes.ts:45-47` |
| [`landingFailureText`](#interface-landingFailureText) | function | ×1 | ×2 | The note of a store's failed landing; the message of an error that is not the factory's own, e.g. git's, on one line. | `packages/agent-factory/src/plan/plan-notes.ts:34-37` |
| [`NoteIdentity`](#interface-NoteIdentity) | type | ×0 | ×0 | What identifies a note: its writer and the beginning of its text. | `packages/agent-factory/src/plan/plan-notes.ts:14` |

<a id="interface-noteFailureOnce"></a>

**`noteFailureOnce`** · `packages/agent-factory/src/plan/plan-notes.ts:25-29` · function · ×4 files · ×5 uses

```ts
export async function noteFailureOnce(waves: WaveFile[], beginning: string, rest = "", card?: FactoryCard): Promise<void>
```

Tells the supervisor `beginning` followed by `rest` on the most recently ended of `waves`, as a failure of the plan,
unless one of them carries a note with that beginning; nothing without a wave.

<a id="interface-isNoted"></a>

**`isNoted`** · `packages/agent-factory/src/plan/plan-notes.ts:17-19` · function · ×2 files · ×2 uses

```ts
export function isNoted(waves: readonly WaveFile[], { by, beginning }: NoteIdentity, since = ""): boolean
```

Whether one of `waves` carries the note, written at `since` or later.

<a id="interface-missingMessageText"></a>

**`missingMessageText`** · `packages/agent-factory/src/plan/plan-notes.ts:40-42` · function · ×2 files · ×2 uses

```ts
export function missingMessageText(planName: string, planId: string): string
```

What a landing refused for want of the plan's commit message says, to its caller and once to the supervisor.

<a id="interface-isLandingFailureNoted"></a>

**`isLandingFailureNoted`** · `packages/agent-factory/src/plan/plan-notes.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function isLandingFailureNoted(planName: string, waves: readonly WaveFile[], since: string): boolean
```

Whether one of the plan's `waves` carries a `landingFailureText` of any of its stores, written at `since` or later.

<a id="interface-landingFailureText"></a>

**`landingFailureText`** · `packages/agent-factory/src/plan/plan-notes.ts:34-37` · function · ×1 files · ×2 uses

```ts
export function landingFailureText({ plan, repo }: PlanState, error: unknown): string
```

The note of a store's failed landing; the message of an error that is not the factory's own, e.g. git's, on one line.

<a id="interface-NoteIdentity"></a>

**`NoteIdentity`** · `packages/agent-factory/src/plan/plan-notes.ts:14` · type · ×0 files · ×0 uses

```ts
export type NoteIdentity
```

What identifies a note: its writer and the beginning of its text.
