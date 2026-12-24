# `packages/harness-bridge/src/conformance/usage.ts`

Conformance tests for a harness's subscription meters, the readings of how much of a plan is used.

Consumes:
- The exact meters the subject expects, in order; an empty list for a harness without meters

Provides:
- Proof that the engine answers those meters, and `not_found` for a harness it does not list

Invariants:
- A harness that declares `usage` must have `subject.usageMeters` set, else the test throws

Facts:
- An engine may read meters in the background, so the suite asks again until they match or a deadline passes: a first wrong answer is no failure
- This is plan usage per harness, not the token usage of a turn or a session's context

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerUsageSuite`](#interface-registerUsageSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/usage.ts:16-46` |

<a id="interface-registerUsageSuite"></a>

**`registerUsageSuite`** · `packages/harness-bridge/src/conformance/usage.ts:16-46` · function · ×1 files · ×1 uses

```ts
export function registerUsageSuite(subject: ConformanceSubject): void
```
