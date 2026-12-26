# `src/frontend/lib/client/setup.ts`

Defines what the data layer needs from its platform (API address, storage, page signals) and holds the installed one.

The data layer reaches storage, display frames, network and visibility signals and the server address through an adapter the app hands it once at start, not through the browser or desktop API itself. This lets the same layer run in the browser, the desktop app and tests.

Consumes:
- One platform adapter from the app, installed before the first request; the browser and desktop one is `lib/clientSetup.ts`

Provides:
- The backend's API base address, storage, display-frame scheduling, whether the app is hidden, and online, offline, foreground and storage-change signals for the whole layer

Invariants:
- Storage implementations never throw; persistence is best effort
- The layer reads the API base at call time and never caches it, because the desktop app's chosen server can change; an open notebook's Jupyter connection keeps the address it was created with

State:
- The installed platform, on `globalThis` under a registered symbol

Facts:
- Any use before the platform is installed throws an error naming the missing setup
- The platform sits on `globalThis` rather than in a module variable so a module reloaded alone (hot reload, reset test modules) still finds it
- Optional signals fall back to a no-op and a platform that cannot tell visibility counts as never hidden; frame scheduling falls back to a 50 ms timer, also when the page is hidden and no frame comes

## Directory

- [`src/frontend/lib/client/`](../client.md)

## Imported by

- [`src/frontend/lib/client/api/shareLinks.ts`](api/shareLinks.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md)
- [`src/frontend/lib/client/http/deviceId.ts`](http/deviceId.ts.md)
- [`src/frontend/lib/client/index.ts`](index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](state/liveThread.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](state/sessionRows.ts.md)
- [`src/frontend/lib/client/streams/changes.ts`](streams/changes.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](streams/connection.ts.md)
- [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md)
- [`src/frontend/lib/client/urls.ts`](urls.ts.md)
- [`src/frontend/vitest.setup.ts`](../../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`configureClient`](#interface-configureClient) | function | ×5 | ×6 | Install the platform every request and stream of the layer uses; call once, before the first request. | `src/frontend/lib/client/setup.ts:41-43` |
| [`getApiBase`](#interface-getApiBase) | function | ×5 | ×15 |  | `src/frontend/lib/client/setup.ts:52-54` |
| [`onForeground`](#interface-onForeground) | function | ×5 | ×5 | `listener` on every return to the foreground; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:77-79` |
| [`clientPlatform`](#interface-clientPlatform) | function | ×3 | ×4 | The installed platform; throws before `configureClient`. | `src/frontend/lib/client/setup.ts:46-50` |
| [`isHidden`](#interface-isHidden) | function | ×2 | ×3 | Whether the app is out of sight; never when the platform cannot tell. | `src/frontend/lib/client/setup.ts:82-84` |
| [`onOnline`](#interface-onOnline) | function | ×2 | ×3 | `listener` on every network return; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:67-69` |
| [`ClientPlatform`](#interface-ClientPlatform) | interface | ×1 | ×1 |  | `src/frontend/lib/client/setup.ts:14-32` |
| [`onOffline`](#interface-onOffline) | function | ×1 | ×1 | `listener` on every network loss; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:72-74` |
| [`onStorageChange`](#interface-onStorageChange) | function | ×1 | ×1 | `listener` on every write to `storage` by another app instance; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:87-89` |
| [`scheduleFrame`](#interface-scheduleFrame) | function | ×1 | ×1 | Run `callback` at the next display frame, or after a short timer when the platform has none. Returns the cancel. | `src/frontend/lib/client/setup.ts:57-62` |
| [`ClientStorage`](#interface-ClientStorage) | interface | ×0 | ×0 | Persistent key-value storage (device id, read marks); best effort, never throws. | `src/frontend/lib/client/setup.ts:8-12` |

<a id="interface-configureClient"></a>

**`configureClient`** · `src/frontend/lib/client/setup.ts:41-43` · function · ×5 files · ×6 uses

```ts
export function configureClient(platform: ClientPlatform): void
```

Install the platform every request and stream of the layer uses; call once, before the first request.

<a id="interface-getApiBase"></a>

**`getApiBase`** · `src/frontend/lib/client/setup.ts:52-54` · function · ×5 files · ×15 uses

```ts
export function getApiBase(): string
```

<a id="interface-onForeground"></a>

**`onForeground`** · `src/frontend/lib/client/setup.ts:77-79` · function · ×5 files · ×5 uses

```ts
export function onForeground(listener: () => void): () => void
```

`listener` on every return to the foreground; a no-op stop when the platform reports none.

<a id="interface-clientPlatform"></a>

**`clientPlatform`** · `src/frontend/lib/client/setup.ts:46-50` · function · ×3 files · ×4 uses

```ts
export function clientPlatform(): ClientPlatform
```

The installed platform; throws before `configureClient`.

<a id="interface-isHidden"></a>

**`isHidden`** · `src/frontend/lib/client/setup.ts:82-84` · function · ×2 files · ×3 uses

```ts
export function isHidden(): boolean
```

Whether the app is out of sight; never when the platform cannot tell.

<a id="interface-onOnline"></a>

**`onOnline`** · `src/frontend/lib/client/setup.ts:67-69` · function · ×2 files · ×3 uses

```ts
export function onOnline(listener: () => void): () => void
```

`listener` on every network return; a no-op stop when the platform reports none.

<a id="interface-ClientPlatform"></a>

**`ClientPlatform`** · `src/frontend/lib/client/setup.ts:14-32` · interface · ×1 files · ×1 uses

```ts
export interface ClientPlatform
```

<a id="interface-onOffline"></a>

**`onOffline`** · `src/frontend/lib/client/setup.ts:72-74` · function · ×1 files · ×1 uses

```ts
export function onOffline(listener: () => void): () => void
```

`listener` on every network loss; a no-op stop when the platform reports none.

<a id="interface-onStorageChange"></a>

**`onStorageChange`** · `src/frontend/lib/client/setup.ts:87-89` · function · ×1 files · ×1 uses

```ts
export function onStorageChange(listener: (key: string | null) => void): () => void
```

`listener` on every write to `storage` by another app instance; a no-op stop when the platform reports none.

<a id="interface-scheduleFrame"></a>

**`scheduleFrame`** · `src/frontend/lib/client/setup.ts:57-62` · function · ×1 files · ×1 uses

```ts
export function scheduleFrame(callback: () => void): () => void
```

Run `callback` at the next display frame, or after a short timer when the platform has none. Returns the cancel.

<a id="interface-ClientStorage"></a>

**`ClientStorage`** · `src/frontend/lib/client/setup.ts:8-12` · interface · ×0 files · ×0 uses

```ts
export interface ClientStorage
```

Persistent key-value storage (device id, read marks); best effort, never throws.
