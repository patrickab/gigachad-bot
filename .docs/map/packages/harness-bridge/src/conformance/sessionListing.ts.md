# `packages/harness-bridge/src/conformance/sessionListing.ts`

Conformance tests for finding sessions: listing, paging, filtering, archiving, pinning and searching.

Consumes:
- The capabilities `archive`, `pin` and `search`; listing itself is required of every harness

Provides:
- Proof that listed sessions come newest first and equal what reading each one answers
- Proof that paging loses and repeats no session
- Proof that the archived and pinned filters work both ways, true and false

Invariants:
- Each test uses workspaces of its own, so sessions of other suites never show in a filtered list

Facts:
- Sessions must be listed before they had any turn
- Calls expected to reject are started one at a time: a second rejection waiting meanwhile would count as unhandled

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerSessionListingSuite`](#interface-registerSessionListingSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/sessionListing.ts:21-165` |

<a id="interface-registerSessionListingSuite"></a>

**`registerSessionListingSuite`** · `packages/harness-bridge/src/conformance/sessionListing.ts:21-165` · function · ×1 files · ×1 uses

```ts
export function registerSessionListingSuite(subject: ConformanceSubject): void
```
