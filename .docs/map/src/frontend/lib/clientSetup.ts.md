# `src/frontend/lib/clientSetup.ts`

Tells the data layer where the backend is and how to reach browser storage and page signals

The data layer knows nothing about the browser or the desktop app. This file supplies that platform: which backend address to use, storage, animation frames, and online, focus and storage events. Every page that talks to the backend installs it before its first request.

Consumes:
- The build-time API base setting, which can be a path for factory previews
- The local dev backend's address, which next.config.mjs inlines as `process.env.LOCAL_BACKEND_API_BASE` and vitest.config.ts sets for tests
- The server address the user chose in the desktop app
- The request marks and the stream message count of `lib/perf`, which do nothing until a page turns recording on

Provides:
- The backend address: the configured one, else the local dev backend on a loopback page, else the page's own /api
- Window signals that are listened to only while someone subscribes

Invariants:
- The app layout repeats the address rules in an inline script that loads the theme stylesheet before hydration; both must change together
- It has to be installed before the first request
- What it imports must not load `@/lib/client`: vitest.setup.ts imports this file before a test's mocks are in place

Facts:
- In the desktop app asking for the address throws until a server was chosen
- No animation frame is scheduled while the page is hidden, because frames stall there
- Importing the platform module here also installs the desktop app's external link handler
- A path as API base resolves against the page's origin, which only the browser knows

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](perf/requestHeaders.ts.md)
- [`src/frontend/lib/perf/streamMessages.ts`](perf/streamMessages.ts.md)
- [`src/frontend/lib/platform/index.ts`](platform/index.ts.md)
- [`src/frontend/lib/storage.ts`](storage.ts.md)

## Imported by

- [`src/frontend/app/layout.tsx`](../app/layout.tsx.md)
- [`src/frontend/app/page.tsx`](../app/page.tsx.md)
- [`src/frontend/app/present/page.tsx`](../app/present/page.tsx.md)
- [`src/frontend/app/share/page.tsx`](../app/share/page.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/vitest.setup.ts`](../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`browserClientPlatform`](#interface-browserClientPlatform) | constant | ×5 | ×6 |  | `src/frontend/lib/clientSetup.ts:86-98` |
| [`LOCAL_BACKEND_API_BASE`](#interface-LOCAL_BACKEND_API_BASE) | constant | ×1 | ×1 | SAFETY: next.config.mjs sets it for every build and dev server, vitest.config.ts for the tests | `src/frontend/lib/clientSetup.ts:21` |
| [`LOOPBACK_HOSTNAMES`](#interface-LOOPBACK_HOSTNAMES) | constant | ×1 | ×1 | Page hostnames on which the browser talks to the local dev backend directly. | `src/frontend/lib/clientSetup.ts:19` |

<a id="interface-browserClientPlatform"></a>

**`browserClientPlatform`** · `src/frontend/lib/clientSetup.ts:86-98` · constant · ×5 files · ×6 uses

```ts
export const browserClientPlatform: ClientPlatform
```

<a id="interface-LOCAL_BACKEND_API_BASE"></a>

**`LOCAL_BACKEND_API_BASE`** · `src/frontend/lib/clientSetup.ts:21` · constant · ×1 files · ×1 uses

```ts
export const LOCAL_BACKEND_API_BASE
```

SAFETY: next.config.mjs sets it for every build and dev server, vitest.config.ts for the tests

<a id="interface-LOOPBACK_HOSTNAMES"></a>

**`LOOPBACK_HOSTNAMES`** · `src/frontend/lib/clientSetup.ts:19` · constant · ×1 files · ×1 uses

```ts
export const LOOPBACK_HOSTNAMES
```

Page hostnames on which the browser talks to the local dev backend directly.
