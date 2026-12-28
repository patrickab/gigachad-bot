# `src/frontend/app/m/layout.tsx`

The frame of the phone UI under `/m`: an edge-to-edge viewport and what installs it to the home screen.

Consumes:
- The web app manifest and icons in `public`
- The dark paper colour of `lib/palette.ts`, as the browser's theme colour
- The mobile feature's client setup, which configures the data layer and performance recording for all phone pages

Provides:
- Metadata that lets a phone install the UI as an app
- A viewport that reaches under the notch, so the phone screens add the safe-area padding themselves
- Pages under `/m` render in the browser only, after the server-address prompt where the app has no server address

Invariants:
- The theme colour equals the dark page colour of the shared palette and the manifest's colours; they are written by hand and `lib/theme/__tests__/customTheme.test.ts` compares them

Facts:
- The icons here replace the root layout's, so the favicon is repeated

## Directory

- [`src/frontend/app/m/`](../m.md)

## Imports

- [`src/frontend/features/mobile/MobileClient.tsx`](../../features/mobile/MobileClient.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../../features/mobile/ui.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../../features/settings/ServerAddress.tsx.md)
- [`src/frontend/lib/palette.ts`](../../lib/palette.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/m/layout.tsx:29-31` |
| [`metadata`](#interface-metadata) | constant | ×0 | ×0 |  | `src/frontend/app/m/layout.tsx:12-20` |
| [`viewport`](#interface-viewport) | constant | ×0 | ×0 |  | `src/frontend/app/m/layout.tsx:22-27` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/m/layout.tsx:29-31` · function · ×0 files · ×0 uses

```tsx
export default function MobileLayout({ children }: { children: ReactNode })
```

<a id="interface-metadata"></a>

**`metadata`** · `src/frontend/app/m/layout.tsx:12-20` · constant · ×0 files · ×0 uses

```tsx
export const metadata: Metadata
```

<a id="interface-viewport"></a>

**`viewport`** · `src/frontend/app/m/layout.tsx:22-27` · constant · ×0 files · ×0 uses

```tsx
export const viewport: Viewport
```
