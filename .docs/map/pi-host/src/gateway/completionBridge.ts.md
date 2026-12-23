# `pi-host/src/gateway/completionBridge.ts`

This pi-host's one `CompletionBridge`: the only place that chooses completion-bridge's adapters.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imported by

- [`pi-host/src/gateway/index.ts`](index.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](previewModel.ts.md)
- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`completionBridge`](#interface-completionBridge) | constant | ×3 | ×3 | Pi's models and quota; Anthropic completions through OMP when it is installed, every other one through Pi. | `pi-host/src/gateway/completionBridge.ts:15` |

<a id="interface-completionBridge"></a>

**`completionBridge`** · `pi-host/src/gateway/completionBridge.ts:15` · constant · ×3 files · ×3 uses

```ts
export const completionBridge: CompletionBridge
```

Pi's models and quota; Anthropic completions through OMP when it is installed, every other one through Pi.
