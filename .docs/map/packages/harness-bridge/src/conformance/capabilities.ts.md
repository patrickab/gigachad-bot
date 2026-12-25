# `packages/harness-bridge/src/conformance/capabilities.ts`

Conformance tests that operations a harness does not support are refused as unsupported, naming the capability.

What a harness (the coding agent behind an engine) does support is checked by the suites of the features, except `images` and `liveProgress`, which no suite of the kit covers; this one covers the negative side. It holds the table saying which engine operations each capability gates.

Consumes:
- The capabilities the engine lists for the subject's harness, not the engine's own set

Provides:
- Proof that every operation in the table rejects `unsupported` with the missing capability's name
- The reference table from capability to the operations it gates, without `takeBackPending` and `steerPending`, which act on pending steers and follow-ups

Invariants:
- The table is typed over every capability, so a new capability does not compile until it has an entry
- An engine must check the capability before looking up ids: the calls use unknown checkpoints, turns, images and commands and still expect `unsupported`

Facts:
- An empty entry is deliberate: `statusItems`, `contextFold` and `contextPrune` gate transcript item kinds, `liveProgress` gates event kinds, `fileRestore` and `idleContext` gate one case of an operation
- A test passes without checking anything when the harness declares its capability
- `pendingMessages` is in no entry because `steer` and `queue` gate it together
- `answerDialog` is left out because it names no session and may answer `not_found` instead

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerCapabilitySuite`](#interface-registerCapabilitySuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/capabilities.ts:124-151` |

<a id="interface-registerCapabilitySuite"></a>

**`registerCapabilitySuite`** · `packages/harness-bridge/src/conformance/capabilities.ts:124-151` · function · ×1 files · ×1 uses

```ts
export function registerCapabilitySuite(subject: ConformanceSubject): void
```
