# `src/frontend/lib/client/http/deviceId.ts`

Makes the id by which the backend tells one loaded page's writes from those of all others.

Every loaded page counts as a device of its own, so that the tabs and windows of one browser hear of each other's changes. The id goes out with the HTTP requests, not with event streams and WebSockets.

Provides:
- The `X-Device-Id` header for HTTP requests, and the id for comparing change events

State:
- A random id in module memory, made when the module loads and never stored

Facts:
- A reload gives the page a new id, so the id does not name an installation or a browser

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imported by

- [`src/frontend/lib/client/http/request.ts`](request.ts.md)
- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../state/resources.ts.md)
- [`src/frontend/lib/client/streams/changes.ts`](../streams/changes.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deviceHeaders`](#interface-deviceHeaders) | function | ×2 | ×2 |  | `src/frontend/lib/client/http/deviceId.ts:10-12` |
| [`getDeviceId`](#interface-getDeviceId) | function | ×2 | ×2 |  | `src/frontend/lib/client/http/deviceId.ts:6-8` |

<a id="interface-deviceHeaders"></a>

**`deviceHeaders`** · `src/frontend/lib/client/http/deviceId.ts:10-12` · function · ×2 files · ×2 uses

```ts
export function deviceHeaders(): Record<string, string>
```

<a id="interface-getDeviceId"></a>

**`getDeviceId`** · `src/frontend/lib/client/http/deviceId.ts:6-8` · function · ×2 files · ×2 uses

```ts
export function getDeviceId(): string
```
