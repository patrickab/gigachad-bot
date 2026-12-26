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

- [`deploy/addresses.json`](../../../deploy/addresses.json.md)

## Imported by

- [`genai-host/src/gateway/cheapModel.ts`](cheapModel.ts.md)
- [`genai-host/src/gateway/index.ts`](index.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](previewModel.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`completionBridge`](#interface-completionBridge) | constant | ×4 | ×4 | Pi's models and quota; Anthropic completions through OMP when it is installed, every other one through Pi. | `genai-host/src/gateway/completionBridge.ts:23-26` |

<a id="interface-completionBridge"></a>

**`completionBridge`** · `genai-host/src/gateway/completionBridge.ts:23-26` · constant · ×4 files · ×4 uses

```ts
export const completionBridge: CompletionBridge
```

Pi's models and quota; Anthropic completions through OMP when it is installed, every other one through Pi.
