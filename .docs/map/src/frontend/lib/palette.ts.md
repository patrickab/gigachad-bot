# `src/frontend/lib/palette.ts`

Gives code that cannot use CSS, such as canvas drawing and exports, the active theme's colours

Consumes:
- The theme class and colour variables on the page's root element

Provides:
- The current value of a theme colour, with a built-in fallback when the variable does not resolve
- The active theme name, which is dark unless the root element says light

Facts:
- The fallback colours are fixed here, differ from the stylesheet's values except for the dark ink, and do not follow a change there
- A colour is read once at call time, so drawings have to be redone after a theme switch

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/chat/composer/DrawingCanvas.tsx`](../features/chat/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/terminalTheme.ts`](../features/editor/terminalTheme.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../hooks/useThemeName.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readToken`](#interface-readToken) | function | ×3 | ×6 | Read a role-token value live from the active CSS custom property, falling back to the matching entry in the palette… | `src/frontend/lib/palette.ts:43-50` |
| [`activeThemeName`](#interface-activeThemeName) | function | ×2 | ×2 |  | `src/frontend/lib/palette.ts:32-35` |
| [`ThemeName`](#interface-ThemeName) | type | ×1 | ×1 |  | `src/frontend/lib/palette.ts:23` |

<a id="interface-readToken"></a>

**`readToken`** · `src/frontend/lib/palette.ts:43-50` · function · ×3 files · ×6 uses

```ts
export function readToken(name: ColorToken): string
```

Read a role-token value live from the active CSS custom property,
falling back to the matching entry in the palette spec. Use this
for non-DOM consumers (canvas, SVG fills, exports) that need an
actual color string at render time.

<a id="interface-activeThemeName"></a>

**`activeThemeName`** · `src/frontend/lib/palette.ts:32-35` · function · ×2 files · ×2 uses

```ts
export function activeThemeName(): ThemeName
```

<a id="interface-ThemeName"></a>

**`ThemeName`** · `src/frontend/lib/palette.ts:23` · type · ×1 files · ×1 uses

```ts
export type ThemeName
```
