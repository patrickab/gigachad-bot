# `src/conformance/turnControl.ts`

Conformance suite for interrupt, send during a turn, steer and queue deliveries.

Consumes:
- scenarios busy, slowReply, fail

Provides:
- registerTurnControlSuite(subject)

Invariants:
- Interrupt and conflict tests run on every harness; steer and queue tests return when the capability is not declared
- A steer sent into a running slow turn must answer that turn's TurnId and the steer text must be a user item of that same turn
- A queued message gets its own TurnId; a turn queued behind a failing turn must end and the session accept a plain send afterwards
- steer and queue on an idle session start a turn of their own, as send does

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerTurnControlSuite`](#interface-registerTurnControlSuite) | function | ×1 | ×1 |  | `src/conformance/turnControl.ts:26-176` |

<a id="interface-registerTurnControlSuite"></a>

**`registerTurnControlSuite`** · `src/conformance/turnControl.ts:26-176` · function · ×1 files · ×1 uses

```ts
export function registerTurnControlSuite(subject: ConformanceSubject): void
```
