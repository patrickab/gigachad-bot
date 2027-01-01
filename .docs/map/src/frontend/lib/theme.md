# `src/frontend/lib/theme`

Turns the user's own theme into the app's colors and shows the stored theme before the page is first painted.

A user's own theme is a few values: one hue, an accent strength, a tint and two surface levels per light and dark mode. The colors computed from them are applied to the running page, and the theme can be kept in the browser for the next start. Then a small script inlined into the page shows it before the first paint; where no theme is stored, that script shows the dark theme without glass.

## Where to change

- Add or change a ready-made theme or accent color, or how far the surfaces may be lightened or darkened: `src/frontend/lib/theme/customTheme.ts`
- Change what a browser shows at start before the user's settings are cached there: `src/frontend/lib/theme/startupTheme.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`customTheme.ts`](theme/customTheme.ts.md)   | Derives the app's colors from the user's own theme choices and applies them to the page. |
| [`startupTheme.ts`](theme/startupTheme.ts.md) | Shows the user's stored theme before the first paint, through a small script placed inline in the page. |

## Imports from

- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](client.md)

## Imported by

- [`src/frontend/app/`](../app.md)
- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/lib/settings/`](settings.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CustomTheme`](theme/customTheme.ts.md#interface-CustomTheme) | type | ×2 | ×10 |  | `src/frontend/lib/theme/customTheme.ts:8` |
| [`applyCustomTheme`](theme/customTheme.ts.md#interface-applyCustomTheme) | function | ×2 | ×5 | Shows `theme` on `&lt;html>` at once, null the app's own look; `data-palette` follows once the colors rest, for views that… | `src/frontend/lib/theme/customTheme.ts:279-285` |
| [`ACCENTS`](theme/customTheme.ts.md#interface-ACCENTS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:21-25` |
| [`DEFAULT_THEME`](theme/customTheme.ts.md#interface-DEFAULT_THEME) | constant | ×1 | ×2 | The app's own look, as the values the controls start from. | `src/frontend/lib/theme/customTheme.ts:16` |
| [`LEGACY_THEME_KEYS`](theme/startupTheme.ts.md#interface-LEGACY_THEME_KEYS) | constant | ×1 | ×1 | Keys of a browser that has not cached its user settings yet. | `src/frontend/lib/theme/startupTheme.ts:7` |
| [`LEVEL_RANGE`](theme/customTheme.ts.md#interface-LEVEL_RANGE) | constant | ×1 | ×1 | Range of both surface levels in percent, without the middle grays: no text color reads well on them. | `src/frontend/lib/theme/customTheme.ts:13` |
| [`PASTEL_CHROMA`](theme/customTheme.ts.md#interface-PASTEL_CHROMA) | constant | ×1 | ×4 | Accent strength a hue starts with when there was no accent. | `src/frontend/lib/theme/customTheme.ts:19` |
| [`PRESETS`](theme/customTheme.ts.md#interface-PRESETS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:30-39` |
| [`USER_SETTINGS_CACHE_KEY`](theme/startupTheme.ts.md#interface-USER_SETTINGS_CACHE_KEY) | constant | ×1 | ×3 |  | `src/frontend/lib/theme/startupTheme.ts:4` |
| [`accentFill`](theme/customTheme.ts.md#interface-accentFill) | constant | ×1 | ×5 | The accent's fill at a strength of 0 to 100 percent. | `src/frontend/lib/theme/customTheme.ts:206` |
| [`inGamut`](theme/customTheme.ts.md#interface-inGamut) | function | ×1 | ×1 | The color with the most chroma up to `chroma` that sRGB can show. | `src/frontend/lib/theme/customTheme.ts:123-127` |
| [`linearToSrgb`](theme/customTheme.ts.md#interface-linearToSrgb) | constant | ×1 | ×1 | The sRGB channel, 0 to 1, of a linear one. | `src/frontend/lib/theme/customTheme.ts:107` |
| [`luminanceOfLinear`](theme/customTheme.ts.md#interface-luminanceOfLinear) | constant | ×1 | ×1 | Relative luminance as WCAG defines it, of linear channels from 0 to 1. | `src/frontend/lib/theme/customTheme.ts:110` |
| [`oklabToLinear`](theme/customTheme.ts.md#interface-oklabToLinear) | function | ×1 | ×1 | Linear sRGB, outside 0 to 1 when the screen cannot show the color. | `src/frontend/lib/theme/customTheme.ts:95-104` |
| [`rememberCustomTheme`](theme/customTheme.ts.md#interface-rememberCustomTheme) | function | ×1 | ×1 | Keeps `theme` in this browser for the next start, null forgets it. | `src/frontend/lib/theme/customTheme.ts:288-291` |
| [`startupThemeScript`](theme/startupTheme.ts.md#interface-startupThemeScript) | function | ×1 | ×1 | The inline script that shows the stored theme; dark without glass where none is stored. | `src/frontend/lib/theme/startupTheme.ts:44-46` |
| [`themeColors`](theme/customTheme.ts.md#interface-themeColors) | function | ×1 | ×3 | The colors `theme` gives one mode. | `src/frontend/lib/theme/customTheme.ts:220-233` |
| [`toCss`](theme/customTheme.ts.md#interface-toCss) | constant | ×1 | ×13 |  | `src/frontend/lib/theme/customTheme.ts:129` |

**`CustomTheme`** · `src/frontend/lib/theme/customTheme.ts:8` · type · ×2 files · ×10 uses

```ts
export type CustomTheme
```

**`applyCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:279-285` · function · ×2 files · ×5 uses

```ts
export function applyCustomTheme(theme: CustomTheme | null)
```

Shows `theme` on `<html>` at once, null the app's own look; `data-palette` follows once the colors rest, for views that redraw expensively.

**`ACCENTS`** · `src/frontend/lib/theme/customTheme.ts:21-25` · constant · ×1 files · ×1 uses

```ts
export const ACCENTS: { name: string; hue: number }[]
```

**`DEFAULT_THEME`** · `src/frontend/lib/theme/customTheme.ts:16` · constant · ×1 files · ×2 uses

```ts
export const DEFAULT_THEME: CustomTheme
```

The app's own look, as the values the controls start from.

**`LEGACY_THEME_KEYS`** · `src/frontend/lib/theme/startupTheme.ts:7` · constant · ×1 files · ×1 uses

```ts
export const LEGACY_THEME_KEYS
```

Keys of a browser that has not cached its user settings yet.

**`LEVEL_RANGE`** · `src/frontend/lib/theme/customTheme.ts:13` · constant · ×1 files · ×1 uses

```ts
export const LEVEL_RANGE: Record<ThemeName, { min: number; max: number }>
```

Range of both surface levels in percent, without the middle grays: no text color reads well on them.

**`PASTEL_CHROMA`** · `src/frontend/lib/theme/customTheme.ts:19` · constant · ×1 files · ×4 uses

```ts
export const PASTEL_CHROMA
```

Accent strength a hue starts with when there was no accent.

**`PRESETS`** · `src/frontend/lib/theme/customTheme.ts:30-39` · constant · ×1 files · ×1 uses

```ts
export const PRESETS: { name: string; theme: CustomTheme }[]
```

**`USER_SETTINGS_CACHE_KEY`** · `src/frontend/lib/theme/startupTheme.ts:4` · constant · ×1 files · ×3 uses

```ts
export const USER_SETTINGS_CACHE_KEY
```

**`accentFill`** · `src/frontend/lib/theme/customTheme.ts:206` · constant · ×1 files · ×5 uses

```ts
export const accentFill
```

The accent's fill at a strength of 0 to 100 percent.

**`inGamut`** · `src/frontend/lib/theme/customTheme.ts:123-127` · function · ×1 files · ×1 uses

```ts
export function inGamut(lightness: number, chroma: number, hue: number): Oklch
```

The color with the most chroma up to `chroma` that sRGB can show.

**`linearToSrgb`** · `src/frontend/lib/theme/customTheme.ts:107` · constant · ×1 files · ×1 uses

```ts
export const linearToSrgb
```

The sRGB channel, 0 to 1, of a linear one.

**`luminanceOfLinear`** · `src/frontend/lib/theme/customTheme.ts:110` · constant · ×1 files · ×1 uses

```ts
export const luminanceOfLinear
```

Relative luminance as WCAG defines it, of linear channels from 0 to 1.

**`oklabToLinear`** · `src/frontend/lib/theme/customTheme.ts:95-104` · function · ×1 files · ×1 uses

```ts
export function oklabToLinear([lightness, a, b]: Channels): Channels
```

Linear sRGB, outside 0 to 1 when the screen cannot show the color.

**`rememberCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:288-291` · function · ×1 files · ×1 uses

```ts
export function rememberCustomTheme(theme: CustomTheme | null)
```

Keeps `theme` in this browser for the next start, null forgets it.

**`startupThemeScript`** · `src/frontend/lib/theme/startupTheme.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function startupThemeScript(): string
```

The inline script that shows the stored theme; dark without glass where none is stored.

**`themeColors`** · `src/frontend/lib/theme/customTheme.ts:220-233` · function · ×1 files · ×3 uses

```ts
export function themeColors(theme: CustomTheme, mode: ThemeName): ThemeColors
```

The colors `theme` gives one mode.

**`toCss`** · `src/frontend/lib/theme/customTheme.ts:129` · constant · ×1 files · ×13 uses

```ts
export const toCss
```
