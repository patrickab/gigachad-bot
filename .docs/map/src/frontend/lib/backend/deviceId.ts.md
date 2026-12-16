# `src/frontend/lib/backend/deviceId.ts`

?

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imported by

- [`src/frontend/features/notebook/serviceManager.ts`](../../features/notebook/serviceManager.ts.md)
- [`src/frontend/lib/backend/api/http.ts`](api/http.ts.md)
- [`src/frontend/lib/backend/resources.ts`](resources.ts.md)
- [`src/frontend/lib/backend/syncStream.ts`](syncStream.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deviceHeaders`](#interface-deviceHeaders) | function | ×2 | ×2 |  | `src/frontend/lib/backend/deviceId.ts:17-20` |
| [`getDeviceId`](#interface-getDeviceId) | function | ×2 | ×2 | Per-install id sent as X-Device-Id so the sync feed skips this device's own writes. Undefined on the server or when… | `src/frontend/lib/backend/deviceId.ts:4-15` |

<a id="interface-deviceHeaders"></a>

**`deviceHeaders`** · `src/frontend/lib/backend/deviceId.ts:17-20` · function · ×2 files · ×2 uses

```ts
export function deviceHeaders(): Record<string, string>
```

<a id="interface-getDeviceId"></a>

**`getDeviceId`** · `src/frontend/lib/backend/deviceId.ts:4-15` · function · ×2 files · ×2 uses

```ts
export function getDeviceId(): string | undefined
```

Per-install id sent as X-Device-Id so the sync feed skips this device's own writes. Undefined on the server or when storage is blocked.
