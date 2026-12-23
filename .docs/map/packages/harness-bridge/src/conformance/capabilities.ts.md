# `packages/harness-bridge/src/conformance/capabilities.ts`

Conformance suite checking that every operation of an undeclared capability rejects unsupported with that capability.

A table maps each Capability to the engine calls it gates; a declared capability is left to its group's suite. The calls run on one session created for this suite.

Consumes:
- ConformanceSubject and useEngine/useHarnessCapabilities from subject.ts

Provides:
- registerCapabilitySuite

Invariants:
- CALLS_GATED_BY is Record<Capability, ...>: adding or removing a Capability needs its entry added or removed
- statusItems, contextFold, contextPrune, fileRestore and idleContext gate no operation here (item kinds or cases their own suites check)

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerCapabilitySuite`](#interface-registerCapabilitySuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/capabilities.ts:99-127` |

<a id="interface-registerCapabilitySuite"></a>

**`registerCapabilitySuite`** · `packages/harness-bridge/src/conformance/capabilities.ts:99-127` · function · ×1 files · ×1 uses

```ts
export function registerCapabilitySuite(subject: ConformanceSubject): void
```
