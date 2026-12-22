# `src/conformance/sessionDeletion.ts`

Conformance suite for deleteSession on a running session with a written file and an optional fork.

Consumes:
- scenarios writeFile and busy
- fork capability for the fork check

Provides:
- registerSessionDeletionSuite(subject)

Invariants:
- One deletion runs in beforeAll when delete is declared; the tests check its effects
- The running turn ends interrupted before session.deleted; the session scope iteration ends after session.deleted
- The all scope carries session.deleted and replays exactly it when resumed from an earlier cursor
- Every operation on the deleted id and on an unknown id rejects not_found; the workspace file and a fork stay

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerSessionDeletionSuite`](#interface-registerSessionDeletionSuite) | function | ×1 | ×1 |  | `src/conformance/sessionDeletion.ts:41-113` |

<a id="interface-registerSessionDeletionSuite"></a>

**`registerSessionDeletionSuite`** · `src/conformance/sessionDeletion.ts:41-113` · function · ×1 files · ×1 uses

```ts
export function registerSessionDeletionSuite(subject: ConformanceSubject): void
```
