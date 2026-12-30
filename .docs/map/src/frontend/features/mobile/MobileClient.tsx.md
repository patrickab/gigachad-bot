# `src/frontend/features/mobile/MobileClient.tsx`

Sets up the data layer and performance recording of the phone UI

Used by the layout of `/m`, so that the setup runs for each phone page.

Consumes:
- The browser platform of the data layer

Provides:
- A configured data layer and page recording from the moment its module loads

Invariants:
- The setup stays an import side effect: a screen's first request goes out before its parents' effects run

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/features/mobile/thread/ImageViewer.tsx`](thread/ImageViewer.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../../lib/clientSetup.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/app/m/layout.tsx`](../../app/m/layout.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MobileClient`](#interface-MobileClient) | function | ×1 | ×2 |  | `src/frontend/features/mobile/MobileClient.tsx:14-17` |

<a id="interface-MobileClient"></a>

**`MobileClient`** · `src/frontend/features/mobile/MobileClient.tsx:14-17` · function · ×1 files · ×2 uses

```tsx
export function MobileClient({ children }: { children: ReactNode })
```
