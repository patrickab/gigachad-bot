# `src/frontend/lib/palette.ts`

Gives code that cannot use CSS, such as canvas drawing and exports, the active theme's colours

Consumes:
- The theme class and colour variables on the page's root element

Provides:
- The current value of a role colour (ink, paper, elevated surface) as the stylesheet declares it, possibly OKLCH
- A neutral foreground or background per theme where no stylesheet applies
- The active theme name: light when the root element says so, else dark, and dark without a document

Facts:
- The palette's values live in `packages/chat-ui/src/palette.css`; the neutrals here are deliberately not a copy of it
- A colour is read once at call time, so drawings have to be redone after a theme switch

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/terminalTheme.ts`](../features/editor/terminalTheme.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../hooks/useThemeName.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readToken`](#interface-readToken) | function | ×3 | ×6 | The role color as the active stylesheet declares it, else the theme's neutral. | `src/frontend/lib/palette.ts:28-36` |
| [`activeThemeName`](#interface-activeThemeName) | function | ×2 | ×2 |  | `src/frontend/lib/palette.ts:22-25` |
| [`ThemeName`](#interface-ThemeName) | type | ×1 | ×1 |  | `src/frontend/lib/palette.ts:13` |

<a id="interface-readToken"></a>

**`readToken`** · `src/frontend/lib/palette.ts:28-36` · function · ×3 files · ×6 uses

```ts
export function readToken(name: ColorToken): string
```

The role color as the active stylesheet declares it, else the theme's neutral.

<a id="interface-activeThemeName"></a>

**`activeThemeName`** · `src/frontend/lib/palette.ts:22-25` · function · ×2 files · ×2 uses

```ts
export function activeThemeName(): ThemeName
```

<a id="interface-ThemeName"></a>

**`ThemeName`** · `src/frontend/lib/palette.ts:13` · type · ×1 files · ×1 uses

```ts
export type ThemeName
```
