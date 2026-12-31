# `src/frontend/lib/palette.ts`

Gives code that cannot use CSS, such as canvas drawing and exports, the active theme's colours

Consumes:
- The theme class and colour variables on the page's root element

Provides:
- The current value of a role colour (ink, paper, elevated surface) as the stylesheet declares it, possibly OKLCH
- A neutral foreground or background per theme where no stylesheet applies
- The active theme name: light when the root element says so, else dark, and dark without a document
- The dark theme's paper colour as a fixed hex value, for the browser's and phone's own bars, which read no CSS variable

Facts:
- The palette's values live in `packages/chat-ui/src/palette.css`; the neutrals here are deliberately not a copy of it
- The fixed paper hex must equal the dark palette's paper and the theme and background colour of `public/manifest.webmanifest`; `lib/theme/__tests__/customTheme.test.ts` holds them together
- A colour is read once at call time, so drawings have to be redone after a theme switch

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/app/m/layout.tsx`](../app/m/layout.tsx.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/terminalTheme.ts`](../features/editor/terminalTheme.ts.md)
- [`src/frontend/features/settings/ThemeSection.tsx`](../features/settings/ThemeSection.tsx.md)
- [`src/frontend/hooks/useThemeName.ts`](../hooks/useThemeName.ts.md)
- [`src/frontend/lib/theme/customTheme.ts`](theme/customTheme.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThemeName`](#interface-ThemeName) | type | ×3 | ×12 |  | `src/frontend/lib/palette.ts:11` |
| [`readToken`](#interface-readToken) | function | ×3 | ×6 | The role's color in the active theme; a neutral one where no stylesheet applies. | `src/frontend/lib/palette.ts:26-34` |
| [`activeThemeName`](#interface-activeThemeName) | function | ×2 | ×2 |  | `src/frontend/lib/palette.ts:20-23` |
| [`DARK_PAPER_HEX`](#interface-DARK_PAPER_HEX) | constant | ×1 | ×1 | The dark theme's paper, for the browser's and phone's own bars, which read no CSS variable. | `src/frontend/lib/palette.ts:4` |

<a id="interface-ThemeName"></a>

**`ThemeName`** · `src/frontend/lib/palette.ts:11` · type · ×3 files · ×12 uses

```ts
export type ThemeName
```

<a id="interface-readToken"></a>

**`readToken`** · `src/frontend/lib/palette.ts:26-34` · function · ×3 files · ×6 uses

```ts
export function readToken(name: ColorToken): string
```

The role's color in the active theme; a neutral one where no stylesheet applies.

<a id="interface-activeThemeName"></a>

**`activeThemeName`** · `src/frontend/lib/palette.ts:20-23` · function · ×2 files · ×2 uses

```ts
export function activeThemeName(): ThemeName
```

<a id="interface-DARK_PAPER_HEX"></a>

**`DARK_PAPER_HEX`** · `src/frontend/lib/palette.ts:4` · constant · ×1 files · ×1 uses

```ts
export const DARK_PAPER_HEX
```

The dark theme's paper, for the browser's and phone's own bars, which read no CSS variable.
