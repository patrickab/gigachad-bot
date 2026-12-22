# `packages/harness-bridge/src/t3/engine.ts`

The Engine on the t3 fork: each operation delegates to an operation-group module over one wire connection.

Capabilities are the union of the groups' CAPABILITIES; a bare harness declares all of them except those in the groups' UNPROVEN_CAPABILITIES_BY_HARNESS tables, every other harness none. Groups declare their capabilities in their own modules.

Consumes:
- about 20 operation-group modules under t3/

Provides:
- T3Engine

Invariants:
- capabilitiesOfHarness is the one per-harness declaration; a harness absent from every UNPROVEN table counts as proving every capability

Facts:
- Per-harness UNPROVEN tables live in browser, commands, contextEdits, dialogs, nativeImport, runHooks, statusItems, transcript and turnControl modules

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`packages/harness-bridge/src/t3/browser.ts`](browser.ts.md)
- [`packages/harness-bridge/src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/t3/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`packages/harness-bridge/src/t3/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/t3/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`packages/harness-bridge/src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`packages/harness-bridge/src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`packages/harness-bridge/src/t3/removeTurn.ts`](removeTurn.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/t3/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`packages/harness-bridge/src/t3/sessionSetup.ts`](sessionSetup.ts.md)
- [`packages/harness-bridge/src/t3/statusItems.ts`](statusItems.ts.md)
- [`packages/harness-bridge/src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`packages/harness-bridge/src/t3/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/usage.ts`](usage.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3Engine`](#interface-T3Engine) | class | ×1 | ×1 |  | `packages/harness-bridge/src/t3/engine.ts:167-446` |

<a id="interface-T3Engine"></a>

**`T3Engine`** · `packages/harness-bridge/src/t3/engine.ts:167-446` · class · ×1 files · ×1 uses

```ts
export class T3Engine implements Engine
```
