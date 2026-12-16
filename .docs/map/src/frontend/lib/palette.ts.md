# `src/frontend/lib/palette.ts`

Fallback colors for `readToken` where no CSS custom property resolves (canvas fills, exports).

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/chat/composer/DrawingCanvas.tsx`](../features/chat/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/terminalTheme.ts`](../features/editor/terminalTheme.ts.md)
- [`src/frontend/hooks/useFrameThemeName.ts`](../hooks/useFrameThemeName.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../hooks/useThemeName.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readToken`](#interface-readToken) | function | ×3 | ×6 | Read a role-token value live from the active CSS custom property, falling back to the matching entry in the palette… | `src/frontend/lib/palette.ts:43-50` |
| [`ThemeName`](#interface-ThemeName) | type | ×2 | ×2 |  | `src/frontend/lib/palette.ts:23` |
| [`activeThemeName`](#interface-activeThemeName) | function | ×2 | ×2 |  | `src/frontend/lib/palette.ts:32-35` |

<a id="interface-readToken"></a>

**`readToken`** · `src/frontend/lib/palette.ts:43-50` · function · ×3 files · ×6 uses

```ts
export function readToken(name: ColorToken): string
```

Read a role-token value live from the active CSS custom property,
falling back to the matching entry in the palette spec. Use this
for non-DOM consumers (canvas, SVG fills, exports) that need an
actual color string at render time.

<a id="interface-ThemeName"></a>

**`ThemeName`** · `src/frontend/lib/palette.ts:23` · type · ×2 files · ×2 uses

```ts
export type ThemeName
```

<a id="interface-activeThemeName"></a>

**`activeThemeName`** · `src/frontend/lib/palette.ts:32-35` · function · ×2 files · ×2 uses

```ts
export function activeThemeName(): ThemeName
```
