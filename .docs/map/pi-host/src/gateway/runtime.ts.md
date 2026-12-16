# `pi-host/src/gateway/runtime.ts`

Pi's model runtime for the gateway and /usage: Pi's registry, `auth.json` and token refresh.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imported by

- [`pi-host/src/gateway/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reloadingPiRuntime`](#interface-reloadingPiRuntime) | function | ×1 | ×1 | Pi's runtime, created on first use (a failed start retries), reloading `models.json` when it changed since the last… | `pi-host/src/gateway/runtime.ts:57-83` |

<a id="interface-reloadingPiRuntime"></a>

**`reloadingPiRuntime`** · `pi-host/src/gateway/runtime.ts:57-83` · function · ×1 files · ×1 uses

```ts
export function reloadingPiRuntime(): () => Promise<Models>
```

Pi's runtime, created on first use (a failed start retries), reloading `models.json` when it changed since the last call.
