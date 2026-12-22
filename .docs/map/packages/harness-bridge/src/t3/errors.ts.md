# `packages/harness-bridge/src/t3/errors.ts`

Turns the wire client's failures into the contract's `EngineError`, so no `WireError` leaves the adapter. A failed RPC…

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`packages/harness-bridge/src/t3/browser.ts`](browser.ts.md)
- [`packages/harness-bridge/src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`packages/harness-bridge/src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/t3/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`packages/harness-bridge/src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`packages/harness-bridge/src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/t3/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`packages/harness-bridge/src/t3/sessionSetup.ts`](sessionSetup.ts.md)
- [`packages/harness-bridge/src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`packages/harness-bridge/src/t3/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`translatingWireErrors`](#interface-translatingWireErrors) | function | ×20 | ×53 | Resolves as `operation` does, rejecting a `WireError` as the matching `EngineError`. | `packages/harness-bridge/src/t3/errors.ts:16-22` |
| [`unsupported`](#interface-unsupported) | function | ×13 | ×16 |  | `packages/harness-bridge/src/t3/errors.ts:24-26` |

<a id="interface-translatingWireErrors"></a>

**`translatingWireErrors`** · `packages/harness-bridge/src/t3/errors.ts:16-22` · function · ×20 files · ×53 uses

```ts
export async function translatingWireErrors<Result>(operation: Promise<Result>): Promise<Result>
```

Resolves as `operation` does, rejecting a `WireError` as the matching `EngineError`.

<a id="interface-unsupported"></a>

**`unsupported`** · `packages/harness-bridge/src/t3/errors.ts:24-26` · function · ×13 files · ×16 uses

```ts
export function unsupported(capability: Capability, detail = `requires capability "${capability}"`): EngineError
```
