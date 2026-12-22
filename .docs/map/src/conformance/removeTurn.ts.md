# `src/conformance/removeTurn.ts`

Conformance suite for removeTurn on a harness declaring checkpoints.

Consumes:
- scenarios writeFile and busy
- workspace files on disk

Provides:
- registerRemoveTurnSuite(subject)

Invariants:
- Removing the first turn must leave the transcript with no items at all (toEqual []) and delete the file the turn created
- Restores files to the session's start state, so the subject workspace must have a baseline the engine can restore to

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerRemoveTurnSuite`](#interface-registerRemoveTurnSuite) | function | ×1 | ×1 |  | `src/conformance/removeTurn.ts:31-121` |

<a id="interface-registerRemoveTurnSuite"></a>

**`registerRemoveTurnSuite`** · `src/conformance/removeTurn.ts:31-121` · function · ×1 files · ×1 uses

```ts
export function registerRemoveTurnSuite(subject: ConformanceSubject): void
```
