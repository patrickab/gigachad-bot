# `genai-host/src/gateway/completionBridge.ts`

Chooses which coding harness runs model completions here: Anthropic via OMP if set up and enabled, the rest via Pi.

genai-host shares this one completion backend between its HTTP routes, the check of the preview model and its shutdown. OMP and Pi are the two agent harnesses the completion-bridge package has adapters for.

Consumes:
- The completion-bridge package, whose routing decides per request between the two adapters
- The addresses of OMP's broker and gateway in deploy/addresses.json, handed to the package, which holds none itself

Provides:
- One shared bridge instance for completions, model catalogue and provider quota

Invariants:
- This is the only place in genai-host that picks completion-bridge adapters

State:
- The bridge instance lives for the process; server.ts closes it at shutdown

Facts:
- Loading the module starts nothing: Pi's runtime and OMP's services start with the first call that needs them
- The model catalogue and quota come from Pi only

## Directory

- [`genai-host/src/gateway/`](../gateway.md)

## Imports

- [`genai-host/src/auth.ts`](../auth.ts.md)
- [`genai-host/src/tools/backend.ts`](../tools/backend.ts.md)

## Imported by

- [`genai-host/src/gateway/cheapModel.ts`](cheapModel.ts.md)
- [`genai-host/src/gateway/index.ts`](index.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](previewModel.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`completionBridge`](#interface-completionBridge) | constant | ×4 | ×4 | Everything runs on Pi, so a completion is billed to the account Pi is switched to, or to an API key once all are used… | `genai-host/src/gateway/completionBridge.ts:40-42` |
| [`backendClaudeCredits`](#interface-backendClaudeCredits) | function | ×0 | ×0 | The Claude accounts and API keys the backend keeps. | `genai-host/src/gateway/completionBridge.ts:19-37` |

<a id="interface-completionBridge"></a>

**`completionBridge`** · `genai-host/src/gateway/completionBridge.ts:40-42` · constant · ×4 files · ×4 uses

```ts
export const completionBridge: CompletionBridge
```

Everything runs on Pi, so a completion is billed to the account Pi is switched to, or to an API key once all are used up.

<a id="interface-backendClaudeCredits"></a>

**`backendClaudeCredits`** · `genai-host/src/gateway/completionBridge.ts:19-37` · function · ×0 files · ×0 uses

```ts
export function backendClaudeCredits(requestBackend: () => Promise<BackendRequest>): ClaudeCredits
```

The Claude accounts and API keys the backend keeps.
