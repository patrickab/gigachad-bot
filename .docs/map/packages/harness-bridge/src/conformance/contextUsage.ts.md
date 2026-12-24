# `packages/harness-bridge/src/conformance/contextUsage.ts`

Conformance tests for how many context tokens a session uses, read on demand and announced live.

Checks that the number starts at zero, rises with a turn, is announced on the session's event stream, and goes back when the session is rewound to an earlier checkpoint.

Consumes:
- The capability `contextUsage`, and `checkpoints` for the rewind tests

Provides:
- Proof that the announced usage equals the one read
- Proof that after a rewind neither the read nor the stream shows usage of the dropped turns

Facts:
- Usage may be announced before or after the turn's end, so the stream helpers wait for both in either order
- The rewind test that reads the usage back needs a subject whose usage differs between the first and second turn
- Rewinds restore files only where the harness declares `fileRestore`

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerContextUsageSuite`](#interface-registerContextUsageSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/contextUsage.ts:24-121` |

<a id="interface-registerContextUsageSuite"></a>

**`registerContextUsageSuite`** · `packages/harness-bridge/src/conformance/contextUsage.ts:24-121` · function · ×1 files · ×1 uses

```ts
export function registerContextUsageSuite(subject: ConformanceSubject): void
```
