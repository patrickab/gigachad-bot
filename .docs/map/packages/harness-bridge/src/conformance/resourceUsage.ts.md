# `packages/harness-bridge/src/conformance/resourceUsage.ts`

Conformance tests that an engine counts a session's own processes, the children of its tools included.

Consumes:
- The conformance subject: its `busy` and `childProcess` scenarios and, if given, `closeIdleProcess`
- The declared capability `resourceUsage`: without it every test returns early and passes

Provides:
- Proof that a session without a running process answers `null` and an unknown one rejects `not_found`
- Proof that a tool's child process is counted for its own session and not for another running one

Facts:
- The counting test passes unchecked without a `childProcess` scenario or where the CPU time is `null`
- It polls until the child's CPU time shows, so an engine that never counts it fails only by the test's timeout

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerResourceUsageSuite`](#interface-registerResourceUsageSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/resourceUsage.ts:22-86` |

<a id="interface-registerResourceUsageSuite"></a>

**`registerResourceUsageSuite`** · `packages/harness-bridge/src/conformance/resourceUsage.ts:22-86` · function · ×1 files · ×1 uses

```ts
export function registerResourceUsageSuite(subject: ConformanceSubject): void
```
