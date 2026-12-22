# `src/t3/errors.ts`

Maps wire client failures to the contract's EngineError by the fork's error tag.

Consumes:
- WireError from wire.ts (kind, serverError._tag)

Provides:
- translatingWireErrors(promise)
- unsupported(capability, detail?)

Invariants:
- Only OrchestrationV2GetThreadProjectionError maps to not_found; every other RPC failure tag maps to invalid_input
- Non-WireError throws pass unchanged

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/browser.ts`](browser.ts.md)
- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`src/t3/commands.ts`](commands.ts.md)
- [`src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/dialogs.ts`](dialogs.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/index.ts`](index.ts.md)
- [`src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`src/t3/runHooks.ts`](runHooks.ts.md)
- [`src/t3/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/sessionSetup.ts`](sessionSetup.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`translatingWireErrors`](#interface-translatingWireErrors) | function | ×20 | ×53 | Resolves as `operation` does, rejecting a `WireError` as the matching `EngineError`. | `src/t3/errors.ts:16-22` |
| [`unsupported`](#interface-unsupported) | function | ×13 | ×16 |  | `src/t3/errors.ts:24-26` |

<a id="interface-translatingWireErrors"></a>

**`translatingWireErrors`** · `src/t3/errors.ts:16-22` · function · ×20 files · ×53 uses

```ts
export async function translatingWireErrors<Result>(operation: Promise<Result>): Promise<Result>
```

Resolves as `operation` does, rejecting a `WireError` as the matching `EngineError`.

<a id="interface-unsupported"></a>

**`unsupported`** · `src/t3/errors.ts:24-26` · function · ×13 files · ×16 uses

```ts
export function unsupported(capability: Capability, detail = `requires capability "${capability}"`): EngineError
```
