# `packages/harness-bridge/src/conformance/sessionDeletion.ts`

Conformance tests for deleting a session while a turn runs, and what must survive the deletion.

One deletion runs before the tests, which each check one of its effects. It hits the hard case: a running turn, a written file and, where supported, a fork.

Consumes:
- The capability `delete`, and `fork` for the check that a fork survives

Provides:
- Proof that the running turn ends interrupted before the deletion is announced, and the session's stream ends with that announcement
- Proof that the all-sessions stream carries the deletion and replays it from an earlier cursor
- Proof that reading, sending to, interrupting, deleting and following the deleted id fail `not_found`, while workspace files and forks stay

State:
- The outcome of the one deletion, recorded before the tests

Facts:
- The setup waits for an event of the session in the all-sessions stream before deleting: the replay test needs a cursor from before the deletion

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerSessionDeletionSuite`](#interface-registerSessionDeletionSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/sessionDeletion.ts:41-113` |

<a id="interface-registerSessionDeletionSuite"></a>

**`registerSessionDeletionSuite`** · `packages/harness-bridge/src/conformance/sessionDeletion.ts:41-113` · function · ×1 files · ×1 uses

```ts
export function registerSessionDeletionSuite(subject: ConformanceSubject): void
```
