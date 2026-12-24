# `src/frontend/app/page.tsx`

The main page `/`: connects the frontend to its backend and shows the whole app.
Entry: Main app page `/`

On phone-sized touch screens it also offers the phone UI, until the user dismisses the offer.

Consumes:
- The browser or desktop platform setup of `lib/clientSetup.ts`

Provides:
- A configured data layer before any view of the desktop page sends a request

Invariants:
- The data layer is configured at module load, not in an effect: the views' backend requests take the backend's address from it

Facts:
- Under `next dev` the imported app entry is swapped for `AppEntry.dev.tsx` by an alias in `next.config.mjs`; the alias matches the `@/app/_components/AppEntry` import path used here

## Directory

- [`src/frontend/app/`](../app.md)

## Imports

- [`src/frontend/app/_components/AppEntry.tsx`](_components/AppEntry.tsx.md)
- [`src/frontend/features/mobile/PhoneOffer.tsx`](../features/mobile/PhoneOffer.tsx.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../lib/clientSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/page.tsx:14-21` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/page.tsx:14-21` · function · ×0 files · ×0 uses

```tsx
export default function Home()
```
