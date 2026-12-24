# `packages/harness-bridge/src/conformance/statusItems.ts`

Conformance tests for the status lines a harness sets, changes and clears in a session.

A status line is a short keyed text such as the number of running builds. The suite checks how it changes live, what the transcript keeps, and that a reconnect replays the same changes.

Consumes:
- The subject's `setStatus` scenario, required where the harness declares `statusItems`

Provides:
- Proof that a key's first line is an added item and every later change, clearing included, an update of the same id
- Proof that the transcript holds only the lines set now

Facts:
- Clearing is an update with null text, not a removal event: a consumer drops the line itself

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerStatusItemSuite`](#interface-registerStatusItemSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/statusItems.ts:24-83` |

<a id="interface-registerStatusItemSuite"></a>

**`registerStatusItemSuite`** · `packages/harness-bridge/src/conformance/statusItems.ts:24-83` · function · ×1 files · ×1 uses

```ts
export function registerStatusItemSuite(subject: ConformanceSubject): void
```
