# `src/frontend/lib/client/http/deviceId.ts`

Creates and keeps the id that identifies this installation to the backend.

The id goes out with the HTTP requests, not with event streams and WebSockets, so the feed of changes can tell this device's own writes from those of other devices.

Consumes:
- The platform's persistent storage

Provides:
- The `X-Device-Id` header for HTTP requests, and the id for comparing change events

State:
- The id, in the platform's storage

Facts:
- The id is read back after it is stored: with blocked storage there is none, rather than a new one per request
- Without an id no change can be recognised as this device's own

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
