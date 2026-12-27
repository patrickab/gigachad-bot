# `src/frontend/lib/theme/customTheme.ts`

The user's own theme: turns one hue, an accent strength, a tint and two surface levels per mode into the app's colors.

## Directory

- [`src/frontend/lib/theme/`](../theme.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../client/index.ts.md)
- [`src/frontend/lib/palette.ts`](../palette.ts.md)
- [`src/frontend/lib/storage.ts`](../storage.ts.md)

## Imported by

- [`src/frontend/features/settings/ThemeSection.tsx`](../../features/settings/ThemeSection.tsx.md)
- [`src/frontend/lib/settings/userSettings.ts`](../settings/userSettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CustomTheme`](#interface-CustomTheme) | type | ×2 | ×10 |  | `src/frontend/lib/theme/customTheme.ts:11` |
| [`applyCustomTheme`](#interface-applyCustomTheme) | function | ×2 | ×5 | Shows `theme` on `&lt;html>`, null the app's own look. The stylesheet follows at once. | `src/frontend/lib/theme/customTheme.ts:280-290` |
| [`ACCENTS`](#interface-ACCENTS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:27-31` |
| [`DEFAULT_THEME`](#interface-DEFAULT_THEME) | constant | ×1 | ×1 | The app's own look, as the values the controls start from. | `src/frontend/lib/theme/customTheme.ts:22` |
| [`LEVEL_RANGE`](#interface-LEVEL_RANGE) | constant | ×1 | ×1 | Range of both surface levels. The middle grays between the modes are left out: no text color reads well on them. | `src/frontend/lib/theme/customTheme.ts:19` |
| [`PASTEL_CHROMA`](#interface-PASTEL_CHROMA) | constant | ×1 | ×4 | Accent strength a hue starts with when there was no accent. | `src/frontend/lib/theme/customTheme.ts:25` |
| [`PRESETS`](#interface-PRESETS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:36-45` |
| [`accentFill`](#interface-accentFill) | constant | ×1 | ×5 | The accent's fill at a strength of 0 to 100 percent. | `src/frontend/lib/theme/customTheme.ts:204` |
| [`inGamut`](#interface-inGamut) | function | ×1 | ×1 | The color with the most chroma up to `chroma` that sRGB can show. | `src/frontend/lib/theme/customTheme.ts:126-130` |
| [`rememberCustomTheme`](#interface-rememberCustomTheme) | function | ×1 | ×1 | Keeps the derived variables in this browser, for the startup script. | `src/frontend/lib/theme/customTheme.ts:293-296` |
| [`themeColors`](#interface-themeColors) | function | ×1 | ×3 | The colors `theme` gives one mode. | `src/frontend/lib/theme/customTheme.ts:218-230` |
| [`toCss`](#interface-toCss) | constant | ×1 | ×13 |  | `src/frontend/lib/theme/customTheme.ts:132` |
| [`Accent`](#interface-Accent) | interface | ×0 | ×0 |  | `src/frontend/lib/theme/customTheme.ts:187-194` |
| [`BASE`](#interface-BASE) | constant | ×0 | ×0 | The values of `palette.css` a theme is derived from; `customTheme.test.ts` holds the two together. | `src/frontend/lib/theme/customTheme.ts:66-85` |
| [`CUSTOM_THEME_CACHE_KEY`](#interface-CUSTOM_THEME_CACHE_KEY) | constant | ×0 | ×0 | Browser key of the active theme's derived variables; `app/layout.tsx` sets them before the first paint. | `src/frontend/lib/theme/customTheme.ts:16` |
| [`Oklch`](#interface-Oklch) | type | ×0 | ×0 | Lightness in percent, chroma, hue in degrees. | `src/frontend/lib/theme/customTheme.ts:13` |
| [`ThemeColors`](#interface-ThemeColors) | interface | ×0 | ×0 |  | `src/frontend/lib/theme/customTheme.ts:196-201` |
| [`contrast`](#interface-contrast) | function | ×0 | ×0 | WCAG contrast of two colors, 1 to 21. | `src/frontend/lib/theme/customTheme.ts:120-123` |
| [`themeVariables`](#interface-themeVariables) | function | ×0 | ×0 | The CSS variables that show `theme`, for both modes. | `src/frontend/lib/theme/customTheme.ts:233-258` |

<a id="interface-CustomTheme"></a>

**`CustomTheme`** · `src/frontend/lib/theme/customTheme.ts:11` · type · ×2 files · ×10 uses

```ts
export type CustomTheme
```

<a id="interface-applyCustomTheme"></a>

**`applyCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:280-290` · function · ×2 files · ×5 uses

```ts
export function applyCustomTheme(theme: CustomTheme | null)
```

Shows `theme` on `<html>`, null the app's own look. The stylesheet follows at once.

`data-palette` changes only once the colors rest: diagrams, plots and terminals redraw on it (`hooks/usePaletteKey.ts`).

<a id="interface-ACCENTS"></a>

**`ACCENTS`** · `src/frontend/lib/theme/customTheme.ts:27-31` · constant · ×1 files · ×1 uses

```ts
export const ACCENTS: { name: string; hue: number }[]
```

<a id="interface-DEFAULT_THEME"></a>

**`DEFAULT_THEME`** · `src/frontend/lib/theme/customTheme.ts:22` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_THEME: CustomTheme
```

The app's own look, as the values the controls start from.

<a id="interface-LEVEL_RANGE"></a>

**`LEVEL_RANGE`** · `src/frontend/lib/theme/customTheme.ts:19` · constant · ×1 files · ×1 uses

```ts
export const LEVEL_RANGE: Record<ThemeName, { min: number; max: number }>
```

Range of both surface levels. The middle grays between the modes are left out: no text color reads well on them.

<a id="interface-PASTEL_CHROMA"></a>

**`PASTEL_CHROMA`** · `src/frontend/lib/theme/customTheme.ts:25` · constant · ×1 files · ×4 uses

```ts
export const PASTEL_CHROMA
```

Accent strength a hue starts with when there was no accent.

<a id="interface-PRESETS"></a>

**`PRESETS`** · `src/frontend/lib/theme/customTheme.ts:36-45` · constant · ×1 files · ×1 uses

```ts
export const PRESETS: { name: string; theme: CustomTheme }[]
```

<a id="interface-accentFill"></a>

**`accentFill`** · `src/frontend/lib/theme/customTheme.ts:204` · constant · ×1 files · ×5 uses

```ts
export const accentFill
```

The accent's fill at a strength of 0 to 100 percent.

<a id="interface-inGamut"></a>

**`inGamut`** · `src/frontend/lib/theme/customTheme.ts:126-130` · function · ×1 files · ×1 uses

```ts
export function inGamut(lightness: number, chroma: number, hue: number): Oklch
```

The color with the most chroma up to `chroma` that sRGB can show.

<a id="interface-rememberCustomTheme"></a>

**`rememberCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:293-296` · function · ×1 files · ×1 uses

```ts
export function rememberCustomTheme(theme: CustomTheme | null)
```

Keeps the derived variables in this browser, for the startup script.

<a id="interface-themeColors"></a>

**`themeColors`** · `src/frontend/lib/theme/customTheme.ts:218-230` · function · ×1 files · ×3 uses

```ts
export function themeColors(theme: CustomTheme, mode: ThemeName): ThemeColors
```

The colors `theme` gives one mode.

<a id="interface-toCss"></a>

**`toCss`** · `src/frontend/lib/theme/customTheme.ts:132` · constant · ×1 files · ×13 uses

```ts
export const toCss
```

<a id="interface-Accent"></a>

**`Accent`** · `src/frontend/lib/theme/customTheme.ts:187-194` · interface · ×0 files · ×0 uses

```ts
export interface Accent
```

<a id="interface-BASE"></a>

**`BASE`** · `src/frontend/lib/theme/customTheme.ts:66-85` · constant · ×0 files · ×0 uses

```ts
export const BASE: Record<ThemeName, ModePalette>
```

The values of `palette.css` a theme is derived from; `customTheme.test.ts` holds the two together.

<a id="interface-CUSTOM_THEME_CACHE_KEY"></a>

**`CUSTOM_THEME_CACHE_KEY`** · `src/frontend/lib/theme/customTheme.ts:16` · constant · ×0 files · ×0 uses

```ts
export const CUSTOM_THEME_CACHE_KEY
```

Browser key of the active theme's derived variables; `app/layout.tsx` sets them before the first paint.

<a id="interface-Oklch"></a>

**`Oklch`** · `src/frontend/lib/theme/customTheme.ts:13` · type · ×0 files · ×0 uses

```ts
export type Oklch
```

Lightness in percent, chroma, hue in degrees.

<a id="interface-ThemeColors"></a>

**`ThemeColors`** · `src/frontend/lib/theme/customTheme.ts:196-201` · interface · ×0 files · ×0 uses

```ts
export interface ThemeColors
```

<a id="interface-contrast"></a>

**`contrast`** · `src/frontend/lib/theme/customTheme.ts:120-123` · function · ×0 files · ×0 uses

```ts
export function contrast(one: Oklch, other: Oklch): number
```

WCAG contrast of two colors, 1 to 21.

<a id="interface-themeVariables"></a>

**`themeVariables`** · `src/frontend/lib/theme/customTheme.ts:233-258` · function · ×0 files · ×0 uses

```ts
export function themeVariables(theme: CustomTheme): Record<string, string>
```

The CSS variables that show `theme`, for both modes.
