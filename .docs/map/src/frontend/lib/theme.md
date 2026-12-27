# `src/frontend/lib/theme`

?

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`customTheme.ts`](theme/customTheme.ts.md) | The user's own theme: turns one hue, an accent strength, a tint and two surface levels per mode into the app's colors. |

## Imports from

- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](client.md)

## Imported by

- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/lib/settings/`](settings.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CustomTheme`](theme/customTheme.ts.md#interface-CustomTheme) | type | ×2 | ×10 |  | `src/frontend/lib/theme/customTheme.ts:11` |
| [`applyCustomTheme`](theme/customTheme.ts.md#interface-applyCustomTheme) | function | ×2 | ×5 | Shows `theme` on `&lt;html>`, null the app's own look. The stylesheet follows at once. | `src/frontend/lib/theme/customTheme.ts:280-290` |
| [`ACCENTS`](theme/customTheme.ts.md#interface-ACCENTS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:27-31` |
| [`DEFAULT_THEME`](theme/customTheme.ts.md#interface-DEFAULT_THEME) | constant | ×1 | ×1 | The app's own look, as the values the controls start from. | `src/frontend/lib/theme/customTheme.ts:22` |
| [`LEVEL_RANGE`](theme/customTheme.ts.md#interface-LEVEL_RANGE) | constant | ×1 | ×1 | Range of both surface levels. The middle grays between the modes are left out: no text color reads well on them. | `src/frontend/lib/theme/customTheme.ts:19` |
| [`PASTEL_CHROMA`](theme/customTheme.ts.md#interface-PASTEL_CHROMA) | constant | ×1 | ×4 | Accent strength a hue starts with when there was no accent. | `src/frontend/lib/theme/customTheme.ts:25` |
| [`PRESETS`](theme/customTheme.ts.md#interface-PRESETS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:36-45` |
| [`accentFill`](theme/customTheme.ts.md#interface-accentFill) | constant | ×1 | ×5 | The accent's fill at a strength of 0 to 100 percent. | `src/frontend/lib/theme/customTheme.ts:204` |
| [`inGamut`](theme/customTheme.ts.md#interface-inGamut) | function | ×1 | ×1 | The color with the most chroma up to `chroma` that sRGB can show. | `src/frontend/lib/theme/customTheme.ts:126-130` |
| [`rememberCustomTheme`](theme/customTheme.ts.md#interface-rememberCustomTheme) | function | ×1 | ×1 | Keeps the derived variables in this browser, for the startup script. | `src/frontend/lib/theme/customTheme.ts:293-296` |
| [`themeColors`](theme/customTheme.ts.md#interface-themeColors) | function | ×1 | ×3 | The colors `theme` gives one mode. | `src/frontend/lib/theme/customTheme.ts:218-230` |
| [`toCss`](theme/customTheme.ts.md#interface-toCss) | constant | ×1 | ×13 |  | `src/frontend/lib/theme/customTheme.ts:132` |

**`CustomTheme`** · `src/frontend/lib/theme/customTheme.ts:11` · type · ×2 files · ×10 uses

```ts
export type CustomTheme
```

**`applyCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:280-290` · function · ×2 files · ×5 uses

```ts
export function applyCustomTheme(theme: CustomTheme | null)
```

Shows `theme` on `<html>`, null the app's own look. The stylesheet follows at once.

`data-palette` changes only once the colors rest: diagrams, plots and terminals redraw on it (`hooks/usePaletteKey.ts`).

**`ACCENTS`** · `src/frontend/lib/theme/customTheme.ts:27-31` · constant · ×1 files · ×1 uses

```ts
export const ACCENTS: { name: string; hue: number }[]
```

**`DEFAULT_THEME`** · `src/frontend/lib/theme/customTheme.ts:22` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_THEME: CustomTheme
```

The app's own look, as the values the controls start from.

**`LEVEL_RANGE`** · `src/frontend/lib/theme/customTheme.ts:19` · constant · ×1 files · ×1 uses

```ts
export const LEVEL_RANGE: Record<ThemeName, { min: number; max: number }>
```

Range of both surface levels. The middle grays between the modes are left out: no text color reads well on them.

**`PASTEL_CHROMA`** · `src/frontend/lib/theme/customTheme.ts:25` · constant · ×1 files · ×4 uses

```ts
export const PASTEL_CHROMA
```

Accent strength a hue starts with when there was no accent.

**`PRESETS`** · `src/frontend/lib/theme/customTheme.ts:36-45` · constant · ×1 files · ×1 uses

```ts
export const PRESETS: { name: string; theme: CustomTheme }[]
```

**`accentFill`** · `src/frontend/lib/theme/customTheme.ts:204` · constant · ×1 files · ×5 uses

```ts
export const accentFill
```

The accent's fill at a strength of 0 to 100 percent.

**`inGamut`** · `src/frontend/lib/theme/customTheme.ts:126-130` · function · ×1 files · ×1 uses

```ts
export function inGamut(lightness: number, chroma: number, hue: number): Oklch
```

The color with the most chroma up to `chroma` that sRGB can show.

**`rememberCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:293-296` · function · ×1 files · ×1 uses

```ts
export function rememberCustomTheme(theme: CustomTheme | null)
```

Keeps the derived variables in this browser, for the startup script.

**`themeColors`** · `src/frontend/lib/theme/customTheme.ts:218-230` · function · ×1 files · ×3 uses

```ts
export function themeColors(theme: CustomTheme, mode: ThemeName): ThemeColors
```

The colors `theme` gives one mode.

**`toCss`** · `src/frontend/lib/theme/customTheme.ts:132` · constant · ×1 files · ×13 uses

```ts
export const toCss
```
