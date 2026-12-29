# `src/frontend/packages/chat-ui/src/themeColors.ts`

Turns CSS colors, the active theme's among them, into RGB for tools that understand neither `oklch()` nor `var()`.

Consumes:
- A canvas to resolve a CSS color
- The theme's CSS variables on the page's root element

Provides:
- A CSS color as RGBA, null when invisible, unreadable or without a canvas
- A theme role color as `rgb()` or `rgba()`, undefined where nothing resolves it
- The light theme's role colors on white paper, for printing

Invariants:
- Printing colors need each role also defined as `--gc-light-<role>`

Facts:
- Without a canvas (jsdom) there is no color, so callers must handle a missing value

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../../../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/editor/terminalTheme.ts`](../../../features/editor/terminalTheme.ts.md)
- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/diagramPrint.ts`](diagramPrint.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`roleColor`](#interface-roleColor) | function | ×2 | ×3 | The role color `token` (e.g. `--ink`) of the active theme as `rgb()` or `rgba()`, undefined where nothing resolves it. | `src/frontend/packages/chat-ui/src/themeColors.ts:22-29` |
| [`toRgba`](#interface-toRgba) | function | ×2 | ×2 | `color` resolved to RGBA, null when it is invisible or no canvas can read it. | `src/frontend/packages/chat-ui/src/themeColors.ts:10-19` |
| [`RoleColor`](#interface-RoleColor) | type | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/themeColors.ts:31` |
| [`paperColor`](#interface-paperColor) | constant | ×1 | ×3 | `roleColor` of the light theme on white paper, whatever theme is active. | `src/frontend/packages/chat-ui/src/themeColors.ts:34` |
| [`Rgba`](#interface-Rgba) | type | ×0 | ×0 | Channels from 0 to 255. | `src/frontend/packages/chat-ui/src/themeColors.ts:5` |

<a id="interface-roleColor"></a>

**`roleColor`** · `src/frontend/packages/chat-ui/src/themeColors.ts:22-29` · function · ×2 files · ×3 uses

```ts
export function roleColor(token: string): string | undefined
```

The role color `token` (e.g. `--ink`) of the active theme as `rgb()` or `rgba()`, undefined where nothing resolves it.

<a id="interface-toRgba"></a>

**`toRgba`** · `src/frontend/packages/chat-ui/src/themeColors.ts:10-19` · function · ×2 files · ×2 uses

```ts
export function toRgba(color: string): Rgba | null
```

`color` resolved to RGBA, null when it is invisible or no canvas can read it.

<a id="interface-RoleColor"></a>

**`RoleColor`** · `src/frontend/packages/chat-ui/src/themeColors.ts:31` · type · ×1 files · ×2 uses

```ts
export type RoleColor
```

<a id="interface-paperColor"></a>

**`paperColor`** · `src/frontend/packages/chat-ui/src/themeColors.ts:34` · constant · ×1 files · ×3 uses

```ts
export const paperColor: RoleColor
```

`roleColor` of the light theme on white paper, whatever theme is active.

<a id="interface-Rgba"></a>

**`Rgba`** · `src/frontend/packages/chat-ui/src/themeColors.ts:5` · type · ×0 files · ×0 uses

```ts
export type Rgba
```

Channels from 0 to 255.
