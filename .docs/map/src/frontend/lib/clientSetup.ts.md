# `src/frontend/lib/clientSetup.ts`

The browser and desktop app's `ClientPlatform` for the data layer `@/lib/client` (contract client-data-layer, "Setup"):…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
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
| [`browserClientPlatform`](#interface-browserClientPlatform) | constant | ×5 | ×6 |  | `src/frontend/lib/clientSetup.ts:81-90` |
| [`LOCAL_BACKEND_API_BASE`](#interface-LOCAL_BACKEND_API_BASE) | constant | ×1 | ×1 |  | `src/frontend/lib/clientSetup.ts:16` |
| [`LOOPBACK_HOSTNAMES`](#interface-LOOPBACK_HOSTNAMES) | constant | ×1 | ×1 | Page hostnames on which the browser talks to the local dev backend directly. | `src/frontend/lib/clientSetup.ts:15` |

<a id="interface-browserClientPlatform"></a>

**`browserClientPlatform`** · `src/frontend/lib/clientSetup.ts:81-90` · constant · ×5 files · ×6 uses

```ts
export const browserClientPlatform: ClientPlatform
```

<a id="interface-LOCAL_BACKEND_API_BASE"></a>

**`LOCAL_BACKEND_API_BASE`** · `src/frontend/lib/clientSetup.ts:16` · constant · ×1 files · ×1 uses

```ts
export const LOCAL_BACKEND_API_BASE
```

<a id="interface-LOOPBACK_HOSTNAMES"></a>

**`LOOPBACK_HOSTNAMES`** · `src/frontend/lib/clientSetup.ts:15` · constant · ×1 files · ×1 uses

```ts
export const LOOPBACK_HOSTNAMES
```

Page hostnames on which the browser talks to the local dev backend directly.
