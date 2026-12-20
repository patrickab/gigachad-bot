# `src/frontend/lib/client/http/deviceId.ts`

The per-install device id, kept in the platform's storage and sent as `X-Device-Id` on every request.

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imports

- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)

## Imported by

- [`src/frontend/lib/client/http/request.ts`](request.ts.md)
- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../state/resources.ts.md)
- [`src/frontend/lib/client/streams/changes.ts`](../streams/changes.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deviceHeaders`](#interface-deviceHeaders) | function | ×2 | ×2 |  | `src/frontend/lib/client/http/deviceId.ts:15-18` |
| [`getDeviceId`](#interface-getDeviceId) | function | ×2 | ×2 | Per-install id sent as X-Device-Id so the sync feed skips this device's own writes. Undefined when storage keeps… | `src/frontend/lib/client/http/deviceId.ts:7-13` |

<a id="interface-deviceHeaders"></a>

**`deviceHeaders`** · `src/frontend/lib/client/http/deviceId.ts:15-18` · function · ×2 files · ×2 uses

```ts
export function deviceHeaders(): Record<string, string>
```

<a id="interface-getDeviceId"></a>

**`getDeviceId`** · `src/frontend/lib/client/http/deviceId.ts:7-13` · function · ×2 files · ×2 uses

```ts
export function getDeviceId(): string | undefined
```

Per-install id sent as X-Device-Id so the sync feed skips this device's own writes. Undefined when storage keeps nothing (server render, blocked storage).
