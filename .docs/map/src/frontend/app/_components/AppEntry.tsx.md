# `src/frontend/app/_components/AppEntry.tsx`

Decides at startup whether to show the app or, in a desktop app without a server, the server-address prompt.

The prerendered page cannot know the platform, so it always contains the app and the decision falls in the browser. The app must not start before that decision, or it would send requests to a backend nobody has chosen.

Consumes:
- The platform's kind and server address from `lib/platform`

Provides:
- No app effect and no backend request runs while the desktop app has no server address

Invariants:
- The answer never changes while a page lives: choosing an address restarts the app, so nothing subscribes to it
- The first client render matches the prerender, which always assumes an address is present

Facts:
- The suspension that never resolves is deliberate: it keeps the app's server HTML dehydrated until the prompt replaces it
- Under `next dev` the page reaches this file through `AppEntry.dev.tsx`

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/App.tsx`](App.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../../features/settings/ServerAddress.tsx.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)

## Imported by

- [`src/frontend/app/_components/AppEntry.dev.tsx`](AppEntry.dev.tsx.md)
- [`src/frontend/app/page.tsx`](../page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppEntry`](#interface-AppEntry) | function | ×1 | ×1 |  | `src/frontend/app/_components/AppEntry.tsx:30-40` |

<a id="interface-AppEntry"></a>

**`AppEntry`** · `src/frontend/app/_components/AppEntry.tsx:30-40` · function · ×1 files · ×1 uses

```tsx
export function AppEntry()
```
