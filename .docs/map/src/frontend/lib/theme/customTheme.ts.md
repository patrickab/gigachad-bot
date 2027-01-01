# `src/frontend/lib/theme/customTheme.ts`

Derives the app's colors from the user's own theme choices and applies them to the page.

The user picks a hue, an accent strength, a tint and two surface levels for dark and light mode. From these it computes surface, text, status and accent colors as CSS variables, moving lightness where needed so that text stays readable.

Consumes:
- The `custom_theme` user setting
- The base palette values of packages/chat-ui/src/palette.css, copied into this file
- startupTheme.ts, to set the variables on `<html>` and to name the browser's cache key

Provides:
- The theme's presets, accent hues, default and allowed level range for the settings page
- CSS variables `--gc-dark-*` and `--gc-light-*` for both modes, and applying them at once
- Caching the derived variables in the browser for the next start
- Color helpers: gamut fitting, WCAG contrast and color space conversion

Invariants:
- The copied base values must match palette.css
- Surface levels stay out of the middle grays, on which no text color reads well
- Roles that are fainter on purpose keep at least the contrast they have in the app's own look

Facts:
- `data-palette` on `<html>` changes only after the colors rest for 150 ms, for views that redraw expensively
- Chart grid and notebook paper are written as rgb and hex because Plotly and the Jupyter toolkit read no `oklch()`
- The code color scheme is not rewritten: only lightness limits are published for CSS to hold it to

## Directory

- [`src/frontend/lib/theme/`](../theme.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../client/index.ts.md)
- [`src/frontend/lib/palette.ts`](../palette.ts.md)
- [`src/frontend/lib/storage.ts`](../storage.ts.md)
- [`src/frontend/lib/theme/startupTheme.ts`](startupTheme.ts.md)

## Imported by

- [`src/frontend/components/content/plotTheme.ts`](../../components/content/plotTheme.ts.md)
- [`src/frontend/features/settings/ThemeSection.tsx`](../../features/settings/ThemeSection.tsx.md)
- [`src/frontend/lib/settings/userSettings.ts`](../settings/userSettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CustomTheme`](#interface-CustomTheme) | type | ×2 | ×10 |  | `src/frontend/lib/theme/customTheme.ts:8` |
| [`applyCustomTheme`](#interface-applyCustomTheme) | function | ×2 | ×5 | Shows `theme` on `&lt;html>` at once, null the app's own look; `data-palette` follows once the colors rest, for views that… | `src/frontend/lib/theme/customTheme.ts:279-285` |
| [`ACCENTS`](#interface-ACCENTS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:21-25` |
| [`DEFAULT_THEME`](#interface-DEFAULT_THEME) | constant | ×1 | ×2 | The app's own look, as the values the controls start from. | `src/frontend/lib/theme/customTheme.ts:16` |
| [`LEVEL_RANGE`](#interface-LEVEL_RANGE) | constant | ×1 | ×1 | Range of both surface levels in percent, without the middle grays: no text color reads well on them. | `src/frontend/lib/theme/customTheme.ts:13` |
| [`PASTEL_CHROMA`](#interface-PASTEL_CHROMA) | constant | ×1 | ×4 | Accent strength a hue starts with when there was no accent. | `src/frontend/lib/theme/customTheme.ts:19` |
| [`PRESETS`](#interface-PRESETS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:30-39` |
| [`accentFill`](#interface-accentFill) | constant | ×1 | ×5 | The accent's fill at a strength of 0 to 100 percent. | `src/frontend/lib/theme/customTheme.ts:206` |
| [`inGamut`](#interface-inGamut) | function | ×1 | ×1 | The color with the most chroma up to `chroma` that sRGB can show. | `src/frontend/lib/theme/customTheme.ts:123-127` |
| [`linearToSrgb`](#interface-linearToSrgb) | constant | ×1 | ×1 | The sRGB channel, 0 to 1, of a linear one. | `src/frontend/lib/theme/customTheme.ts:107` |
| [`luminanceOfLinear`](#interface-luminanceOfLinear) | constant | ×1 | ×1 | Relative luminance as WCAG defines it, of linear channels from 0 to 1. | `src/frontend/lib/theme/customTheme.ts:110` |
| [`oklabToLinear`](#interface-oklabToLinear) | function | ×1 | ×1 | Linear sRGB, outside 0 to 1 when the screen cannot show the color. | `src/frontend/lib/theme/customTheme.ts:95-104` |
| [`rememberCustomTheme`](#interface-rememberCustomTheme) | function | ×1 | ×1 | Keeps `theme` in this browser for the next start, null forgets it. | `src/frontend/lib/theme/customTheme.ts:288-291` |
| [`themeColors`](#interface-themeColors) | function | ×1 | ×3 | The colors `theme` gives one mode. | `src/frontend/lib/theme/customTheme.ts:220-233` |
| [`toCss`](#interface-toCss) | constant | ×1 | ×13 |  | `src/frontend/lib/theme/customTheme.ts:129` |
| [`Accent`](#interface-Accent) | interface | ×0 | ×0 |  | `src/frontend/lib/theme/customTheme.ts:188-195` |
| [`BASE`](#interface-BASE) | constant | ×0 | ×0 | The values of `packages/chat-ui/src/palette.css` a theme is derived from. | `src/frontend/lib/theme/customTheme.ts:60-79` |
| [`Oklch`](#interface-Oklch) | type | ×0 | ×0 | Lightness in percent, chroma, hue in degrees. | `src/frontend/lib/theme/customTheme.ts:10` |
| [`ThemeColors`](#interface-ThemeColors) | interface | ×0 | ×0 |  | `src/frontend/lib/theme/customTheme.ts:197-203` |
| [`contrast`](#interface-contrast) | function | ×0 | ×0 | WCAG contrast of two colors, 1 to 21. | `src/frontend/lib/theme/customTheme.ts:117-120` |
| [`themeVariables`](#interface-themeVariables) | function | ×0 | ×0 | The CSS variables that show `theme`, for both modes. | `src/frontend/lib/theme/customTheme.ts:236-262` |

<a id="interface-CustomTheme"></a>

**`CustomTheme`** · `src/frontend/lib/theme/customTheme.ts:8` · type · ×2 files · ×10 uses

```ts
export type CustomTheme
```

<a id="interface-applyCustomTheme"></a>

**`applyCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:279-285` · function · ×2 files · ×5 uses

```ts
export function applyCustomTheme(theme: CustomTheme | null)
```

Shows `theme` on `<html>` at once, null the app's own look; `data-palette` follows once the colors rest, for views that redraw expensively.

<a id="interface-ACCENTS"></a>

**`ACCENTS`** · `src/frontend/lib/theme/customTheme.ts:21-25` · constant · ×1 files · ×1 uses

```ts
export const ACCENTS: { name: string; hue: number }[]
```

<a id="interface-DEFAULT_THEME"></a>

**`DEFAULT_THEME`** · `src/frontend/lib/theme/customTheme.ts:16` · constant · ×1 files · ×2 uses

```ts
export const DEFAULT_THEME: CustomTheme
```

The app's own look, as the values the controls start from.

<a id="interface-LEVEL_RANGE"></a>

**`LEVEL_RANGE`** · `src/frontend/lib/theme/customTheme.ts:13` · constant · ×1 files · ×1 uses

```ts
export const LEVEL_RANGE: Record<ThemeName, { min: number; max: number }>
```

Range of both surface levels in percent, without the middle grays: no text color reads well on them.

<a id="interface-PASTEL_CHROMA"></a>

**`PASTEL_CHROMA`** · `src/frontend/lib/theme/customTheme.ts:19` · constant · ×1 files · ×4 uses

```ts
export const PASTEL_CHROMA
```

Accent strength a hue starts with when there was no accent.

<a id="interface-PRESETS"></a>

**`PRESETS`** · `src/frontend/lib/theme/customTheme.ts:30-39` · constant · ×1 files · ×1 uses

```ts
export const PRESETS: { name: string; theme: CustomTheme }[]
```

<a id="interface-accentFill"></a>

**`accentFill`** · `src/frontend/lib/theme/customTheme.ts:206` · constant · ×1 files · ×5 uses

```ts
export const accentFill
```

The accent's fill at a strength of 0 to 100 percent.

<a id="interface-inGamut"></a>

**`inGamut`** · `src/frontend/lib/theme/customTheme.ts:123-127` · function · ×1 files · ×1 uses

```ts
export function inGamut(lightness: number, chroma: number, hue: number): Oklch
```

The color with the most chroma up to `chroma` that sRGB can show.

<a id="interface-linearToSrgb"></a>

**`linearToSrgb`** · `src/frontend/lib/theme/customTheme.ts:107` · constant · ×1 files · ×1 uses

```ts
export const linearToSrgb
```

The sRGB channel, 0 to 1, of a linear one.

<a id="interface-luminanceOfLinear"></a>

**`luminanceOfLinear`** · `src/frontend/lib/theme/customTheme.ts:110` · constant · ×1 files · ×1 uses

```ts
export const luminanceOfLinear
```

Relative luminance as WCAG defines it, of linear channels from 0 to 1.

<a id="interface-oklabToLinear"></a>

**`oklabToLinear`** · `src/frontend/lib/theme/customTheme.ts:95-104` · function · ×1 files · ×1 uses

```ts
export function oklabToLinear([lightness, a, b]: Channels): Channels
```

Linear sRGB, outside 0 to 1 when the screen cannot show the color.

<a id="interface-rememberCustomTheme"></a>

**`rememberCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:288-291` · function · ×1 files · ×1 uses

```ts
export function rememberCustomTheme(theme: CustomTheme | null)
```

Keeps `theme` in this browser for the next start, null forgets it.

<a id="interface-themeColors"></a>

**`themeColors`** · `src/frontend/lib/theme/customTheme.ts:220-233` · function · ×1 files · ×3 uses

```ts
export function themeColors(theme: CustomTheme, mode: ThemeName): ThemeColors
```

The colors `theme` gives one mode.

<a id="interface-toCss"></a>

**`toCss`** · `src/frontend/lib/theme/customTheme.ts:129` · constant · ×1 files · ×13 uses

```ts
export const toCss
```

<a id="interface-Accent"></a>

**`Accent`** · `src/frontend/lib/theme/customTheme.ts:188-195` · interface · ×0 files · ×0 uses

```ts
export interface Accent
```

<a id="interface-BASE"></a>

**`BASE`** · `src/frontend/lib/theme/customTheme.ts:60-79` · constant · ×0 files · ×0 uses

```ts
export const BASE: Record<ThemeName, ModePalette>
```

The values of `packages/chat-ui/src/palette.css` a theme is derived from.

<a id="interface-Oklch"></a>

**`Oklch`** · `src/frontend/lib/theme/customTheme.ts:10` · type · ×0 files · ×0 uses

```ts
export type Oklch
```

Lightness in percent, chroma, hue in degrees.

<a id="interface-ThemeColors"></a>

**`ThemeColors`** · `src/frontend/lib/theme/customTheme.ts:197-203` · interface · ×0 files · ×0 uses

```ts
export interface ThemeColors
```

<a id="interface-contrast"></a>

**`contrast`** · `src/frontend/lib/theme/customTheme.ts:117-120` · function · ×0 files · ×0 uses

```ts
export function contrast(one: Oklch, other: Oklch): number
```

WCAG contrast of two colors, 1 to 21.

<a id="interface-themeVariables"></a>

**`themeVariables`** · `src/frontend/lib/theme/customTheme.ts:236-262` · function · ×0 files · ×0 uses

```ts
export function themeVariables(theme: CustomTheme): Record<string, string>
```

The CSS variables that show `theme`, for both modes.
