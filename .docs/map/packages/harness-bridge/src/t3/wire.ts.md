# `packages/harness-bridge/src/t3/wire.ts`

The t3 adapter's client for the fork's wire: one authenticated WebSocket speaking Effect RPC with JSON serialization,…

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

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
- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`packages/harness-bridge/src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`packages/harness-bridge/src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`packages/harness-bridge/src/t3/piToolHooks.ts`](piToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/removeTurn.ts`](removeTurn.ts.md)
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
| [`Wire`](#interface-Wire) | interface | ×24 | ×92 |  | `packages/harness-bridge/src/t3/wire.ts:35-46` |
| [`WireError`](#interface-WireError) | class | ×1 | ×2 |  | `packages/harness-bridge/src/t3/wire.ts:22-33` |
| [`openWire`](#interface-openWire) | function | ×1 | ×1 | Opens one authenticated connection to the t3 server at `url` (`http://host:port`). | `packages/harness-bridge/src/t3/wire.ts:66-71` |
| [`WireErrorKind`](#interface-WireErrorKind) | type | ×0 | ×0 | Why a wire operation failed. | `packages/harness-bridge/src/t3/wire.ts:20` |

<a id="interface-Wire"></a>

**`Wire`** · `packages/harness-bridge/src/t3/wire.ts:35-46` · interface · ×24 files · ×92 uses

```ts
export interface Wire
```

<a id="interface-WireError"></a>

**`WireError`** · `packages/harness-bridge/src/t3/wire.ts:22-33` · class · ×1 files · ×2 uses

```ts
export class WireError extends Error
```

<a id="interface-openWire"></a>

**`openWire`** · `packages/harness-bridge/src/t3/wire.ts:66-71` · function · ×1 files · ×1 uses

```ts
export async function openWire(options: { url: string; token: string }): Promise<Wire>
```

Opens one authenticated connection to the t3 server at `url` (`http://host:port`).

<a id="interface-WireErrorKind"></a>

**`WireErrorKind`** · `packages/harness-bridge/src/t3/wire.ts:20` · type · ×0 files · ×0 uses

```ts
export type WireErrorKind
```

Why a wire operation failed.
- `unauthorized`: the server refused the token (401)
- `unavailable`: server not reachable, or the connection was lost or closed
- `rpc_failed`: the server answered the RPC with a failure; `serverError` holds it as encoded
