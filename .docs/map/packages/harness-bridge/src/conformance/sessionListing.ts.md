# `packages/harness-bridge/src/conformance/sessionListing.ts`

Conformance tests for finding sessions: listing, paging, filtering, searching, renaming and their flags.

Consumes:
- The capabilities `archive`, `pin`, `visibility`, `rename`, `search` and `fork`; listing itself is required of every harness

Provides:
- Proof that listed sessions come newest first and equal what reading each one answers
- Proof that paging loses and repeats no session
- Proof that the archived and pinned filters work both ways, true and false
- Proof that a session created hidden stays out of `listed` lists until set listed, and that a fork of it is listed unless asked hidden
- Proof that a rename cleans the title and leaves the update time, and that a blank name rejects `invalid_input`

Invariants:
- Each test that creates sessions uses workspaces of its own, so sessions of other suites never show in a filtered list

Facts:
- Sessions must be listed before they had any turn

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerSessionListingSuite`](#interface-registerSessionListingSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/sessionListing.ts:19-202` |

<a id="interface-registerSessionListingSuite"></a>

**`registerSessionListingSuite`** · `packages/harness-bridge/src/conformance/sessionListing.ts:19-202` · function · ×1 files · ×1 uses

```ts
export function registerSessionListingSuite(subject: ConformanceSubject): void
```
