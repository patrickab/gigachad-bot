# `pi-host/src/gateway/runtime.ts`

Pi's model runtime for the gateway and /usage: Pi's registry, `auth.json` and token refresh.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imported by

- [`pi-host/src/gateway/index.ts`](index.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](previewModel.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reloadingPiRuntime`](#interface-reloadingPiRuntime) | function | ×2 | ×2 | Pi's runtime, created on first use (a failed start retries), reloading when either model file changed since the last… | `pi-host/src/gateway/runtime.ts:58-85` |

<a id="interface-reloadingPiRuntime"></a>

**`reloadingPiRuntime`** · `pi-host/src/gateway/runtime.ts:58-85` · function · ×2 files · ×2 uses

```ts
export function reloadingPiRuntime(): () => Promise<Models>
```

Pi's runtime, created on first use (a failed start retries), reloading when either model file changed since the last call.
