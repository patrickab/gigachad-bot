# `src/frontend/packages/chat-ui/src/themeColors.ts`

Turns CSS colors, the active theme's role colors (`palette.css`) among them, into `rgb()`/`rgba()` for consumers that…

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
| [`roleColor`](#interface-roleColor) | function | ×2 | ×3 | The role color `token` (e.g. `--ink`) of the active theme, undefined where no stylesheet or canvas resolves it. | `src/frontend/packages/chat-ui/src/themeColors.ts:28-35` |
| [`toRgba`](#interface-toRgba) | function | ×2 | ×2 | `color` resolved to RGBA, null when it is invisible or no canvas can read it. | `src/frontend/packages/chat-ui/src/themeColors.ts:16-25` |
| [`RoleColor`](#interface-RoleColor) | type | ×1 | ×2 | Gives a role's color, like `roleColor`. | `src/frontend/packages/chat-ui/src/themeColors.ts:38` |
| [`paperColor`](#interface-paperColor) | constant | ×1 | ×3 | `roleColor` of the light theme on white paper, whatever theme is active. | `src/frontend/packages/chat-ui/src/themeColors.ts:41` |
| [`Rgba`](#interface-Rgba) | type | ×0 | ×0 | Channels from 0 to 255. | `src/frontend/packages/chat-ui/src/themeColors.ts:11` |

<a id="interface-roleColor"></a>

**`roleColor`** · `src/frontend/packages/chat-ui/src/themeColors.ts:28-35` · function · ×2 files · ×3 uses

```ts
export function roleColor(token: string): string | undefined
```

The role color `token` (e.g. `--ink`) of the active theme, undefined where no stylesheet or canvas resolves it.

<a id="interface-toRgba"></a>

**`toRgba`** · `src/frontend/packages/chat-ui/src/themeColors.ts:16-25` · function · ×2 files · ×2 uses

```ts
export function toRgba(color: string): Rgba | null
```

`color` resolved to RGBA, null when it is invisible or no canvas can read it.

<a id="interface-RoleColor"></a>

**`RoleColor`** · `src/frontend/packages/chat-ui/src/themeColors.ts:38` · type · ×1 files · ×2 uses

```ts
export type RoleColor
```

Gives a role's color, like `roleColor`.

<a id="interface-paperColor"></a>

**`paperColor`** · `src/frontend/packages/chat-ui/src/themeColors.ts:41` · constant · ×1 files · ×3 uses

```ts
export const paperColor: RoleColor
```

`roleColor` of the light theme on white paper, whatever theme is active.

<a id="interface-Rgba"></a>

**`Rgba`** · `src/frontend/packages/chat-ui/src/themeColors.ts:11` · type · ×0 files · ×0 uses

```ts
export type Rgba
```

Channels from 0 to 255.
