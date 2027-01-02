# `src/frontend/lib/clientSetup.ts`

Tells the data layer where the backend is and how to get the page's frames and signals in browser or desktop app.

The data layer knows nothing about the browser or the desktop app. This file supplies that platform: which backend address to use, animation frames, and online, offline and focus events. Every page that talks to the backend installs it before its first request.

Consumes:
- The build-time API base setting, which can be a path for factory previews
- The local dev backend's address, which next.config.mjs inlines as `process.env.LOCAL_BACKEND_API_BASE` and vitest.config.ts sets for tests
- The server address the user chose in the desktop app
- The request marks and the stream message count of `lib/perf`

Provides:
- The backend address: in the desktop app the chosen server's, else the configured one, else the local dev backend on a loopback page, else the page's own /api
- The inline head script that loads the backend's theme stylesheet without holding back the page; it adds none in a desktop app without a chosen server
- Window signals that are listened to only while someone subscribes

Invariants:
- The same address rules run inline in the page (`themeStylesheetScript`), so the functions written into that script may use only their parameters and browser globals
- It has to be installed before the first request
- What it imports must not load `@/lib/client` at run time: vitest.setup.ts imports this file before a test's mocks are in place

Facts:
- The theme stylesheet is linked with media `print` and switched to `all` once loaded, so a server that never answers does not block the page; the backend's colours can therefore arrive after the first paint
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
- [`src/frontend/lib/platform/desktop.ts`](platform/desktop.ts.md)
- [`src/frontend/lib/platform/index.ts`](platform/index.ts.md)

## Imported by

- [`src/frontend/app/layout.tsx`](../app/layout.tsx.md)
- [`src/frontend/app/page.tsx`](../app/page.tsx.md)
- [`src/frontend/app/present/page.tsx`](../app/present/page.tsx.md)
- [`src/frontend/app/share/page.tsx`](../app/share/page.tsx.md)
- [`src/frontend/features/mobile/MobileClient.tsx`](../features/mobile/MobileClient.tsx.md)
- [`src/frontend/vitest.setup.ts`](../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`browserClientPlatform`](#interface-browserClientPlatform) | constant | ×5 | ×5 |  | `src/frontend/lib/clientSetup.ts:92-102` |
| [`themeStylesheetScript`](#interface-themeStylesheetScript) | function | ×1 | ×1 | The inline head script that loads the backend's color scheme without blocking the page; nothing in a desktop app… | `src/frontend/lib/clientSetup.ts:50-52` |

<a id="interface-browserClientPlatform"></a>

**`browserClientPlatform`** · `src/frontend/lib/clientSetup.ts:92-102` · constant · ×5 files · ×5 uses

```ts
export const browserClientPlatform: ClientPlatform
```

<a id="interface-themeStylesheetScript"></a>

**`themeStylesheetScript`** · `src/frontend/lib/clientSetup.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function themeStylesheetScript(): string
```

The inline head script that loads the backend's color scheme without blocking the page; nothing in a desktop app without a chosen server.
