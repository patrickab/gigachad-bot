# `src/t3/errors.ts`

Turns the wire client's failures into the contract's `EngineError`, so no `WireError` leaves the adapter. A failed RPC…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/index.ts`](index.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`translatingWireErrors`](#interface-translatingWireErrors) | function | ×9 | ×29 | Resolves as `operation` does, rejecting a `WireError` as the matching `EngineError`. | `src/t3/errors.ts:16-22` |
| [`unsupported`](#interface-unsupported) | function | ×5 | ×8 |  | `src/t3/errors.ts:24-26` |

<a id="interface-translatingWireErrors"></a>

**`translatingWireErrors`** · `src/t3/errors.ts:16-22` · function · ×9 files · ×29 uses

```ts
export async function translatingWireErrors<Result>(operation: Promise<Result>): Promise<Result>
```

Resolves as `operation` does, rejecting a `WireError` as the matching `EngineError`.

<a id="interface-unsupported"></a>

**`unsupported`** · `src/t3/errors.ts:24-26` · function · ×5 files · ×8 uses

```ts
export function unsupported(capability: Capability, detail = `requires capability "${capability}"`): EngineError
```
