# `src/conformance/capabilities.ts`

Conformance suite: every operation gated by an undeclared capability rejects unsupported with that capability.

Consumes:
- a table CALLS_GATED_BY from every Capability to the calls it gates

Provides:
- registerCapabilitySuite(subject)

Invariants:
- One test per Capability; it returns when the harness declares it
- The gated call must reject unsupported before any other validation: importNative on a missing path, rewind and removeTurn with unknown ids, send with a 1-byte image, answerSecret and image with unknown ids, injectContext with react true on the idle suite session
- Gated calls run on a single session created in beforeAll
- subagents, statusItems, contextFold, contextPrune and idleContext gate no call of their own (empty lists)

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerCapabilitySuite`](#interface-registerCapabilitySuite) | function | ×1 | ×1 |  | `src/conformance/capabilities.ts:97-125` |

<a id="interface-registerCapabilitySuite"></a>

**`registerCapabilitySuite`** · `src/conformance/capabilities.ts:97-125` · function · ×1 files · ×1 uses

```ts
export function registerCapabilitySuite(subject: ConformanceSubject): void
```
