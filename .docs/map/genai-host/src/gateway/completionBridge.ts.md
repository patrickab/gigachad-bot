# `genai-host/src/gateway/completionBridge.ts`

Builds the one completion backend of this genai-host, which runs model calls through Pi.

completion-bridge is the package that runs completions, the model list and provider quota. Here genai-host sets it up and connects it to the backend for further Claude accounts and API keys.

Consumes:
- The completion-bridge package's Pi adapter
- The backend's Claude relief and spend routes, with genai-host's full token

Provides:
- One shared bridge instance for completions, model catalogue and provider quota

Invariants:
- This is the one place in genai-host that chooses completion-bridge's adapters
- The gateway routes and the preview pin share the one bridge, which the agent engine reaches through the pin; server.ts closes it at shutdown

State:
- The bridge instance lives for the process

Facts:
- Loading the module starts nothing
- A completion is billed to the account Pi is switched to, or to an API key once all accounts are used up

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
