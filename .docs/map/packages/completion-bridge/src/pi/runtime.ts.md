# `packages/completion-bridge/src/pi/runtime.ts`

Pi's model runtime for the Pi adapter: Pi's registry, `auth.json` and token refresh.

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reloadingPiRuntime`](#interface-reloadingPiRuntime) | function | ×1 | ×1 | Pi's runtime, created on first use (a failed start retries), reloading when either model file changed since the last… | `packages/completion-bridge/src/pi/runtime.ts:54-81` |

<a id="interface-reloadingPiRuntime"></a>

**`reloadingPiRuntime`** · `packages/completion-bridge/src/pi/runtime.ts:54-81` · function · ×1 files · ×1 uses

```ts
export function reloadingPiRuntime(): () => Promise<Models>
```

Pi's runtime, created on first use (a failed start retries), reloading when either model file changed since the last call.
