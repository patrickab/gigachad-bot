# `src/frontend/lib/theme/startupTheme.ts`

Shows the user's stored theme before the first paint, through a small script placed inline in the page.

Without it the page would first appear in the default look until the user settings arrive. It reads the settings and derived custom colors cached in the browser and sets the light, glass and custom theme markers on `<html>`.

Consumes:
- User settings and custom theme variables cached in localStorage

Provides:
- The text of the inline startup script
- Setting or removing a derived custom theme on an element
- The localStorage keys of the cached settings and theme

Invariants:
- The two functions whose source runs inline may use only their parameters and browser globals
- The cached custom theme has the shape of the derived theme defined here

Facts:
- The old `theme` and `glass` keys are read only while the browser has not cached user settings
- With nothing stored the page is dark without glass
- The cached custom colors are applied only when the cached settings name a custom theme

## Directory

- [`src/frontend/lib/theme/`](../theme.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../client/index.ts.md)

## Imported by

- [`src/frontend/app/layout.tsx`](../../app/layout.tsx.md)
- [`src/frontend/lib/settings/userSettings.ts`](../settings/userSettings.ts.md)
- [`src/frontend/lib/theme/customTheme.ts`](customTheme.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CUSTOM_THEME_CACHE_KEY`](#interface-CUSTOM_THEME_CACHE_KEY) | constant | ×1 | ×2 |  | `src/frontend/lib/theme/startupTheme.ts:5` |
| [`DerivedTheme`](#interface-DerivedTheme) | interface | ×1 | ×1 | A custom theme as CSS variables, in the shape stored under `CUSTOM_THEME_CACHE_KEY`. | `src/frontend/lib/theme/startupTheme.ts:12-16` |
| [`LEGACY_THEME_KEYS`](#interface-LEGACY_THEME_KEYS) | constant | ×1 | ×1 | Keys of a browser that has not cached its user settings yet. | `src/frontend/lib/theme/startupTheme.ts:7` |
| [`USER_SETTINGS_CACHE_KEY`](#interface-USER_SETTINGS_CACHE_KEY) | constant | ×1 | ×3 |  | `src/frontend/lib/theme/startupTheme.ts:4` |
| [`showDerivedTheme`](#interface-showDerivedTheme) | function | ×1 | ×1 | Shows `theme` on `root` in place of the one before, null the app's own look. | `src/frontend/lib/theme/startupTheme.ts:21-27` |
| [`startupThemeScript`](#interface-startupThemeScript) | function | ×1 | ×1 | The inline script that shows the stored theme; dark without glass where none is stored. | `src/frontend/lib/theme/startupTheme.ts:44-46` |

<a id="interface-CUSTOM_THEME_CACHE_KEY"></a>

**`CUSTOM_THEME_CACHE_KEY`** · `src/frontend/lib/theme/startupTheme.ts:5` · constant · ×1 files · ×2 uses

```ts
export const CUSTOM_THEME_CACHE_KEY
```

<a id="interface-DerivedTheme"></a>

**`DerivedTheme`** · `src/frontend/lib/theme/startupTheme.ts:12-16` · interface · ×1 files · ×1 uses

```ts
export interface DerivedTheme
```

A custom theme as CSS variables, in the shape stored under `CUSTOM_THEME_CACHE_KEY`.

<a id="interface-LEGACY_THEME_KEYS"></a>

**`LEGACY_THEME_KEYS`** · `src/frontend/lib/theme/startupTheme.ts:7` · constant · ×1 files · ×1 uses

```ts
export const LEGACY_THEME_KEYS
```

Keys of a browser that has not cached its user settings yet.

<a id="interface-USER_SETTINGS_CACHE_KEY"></a>

**`USER_SETTINGS_CACHE_KEY`** · `src/frontend/lib/theme/startupTheme.ts:4` · constant · ×1 files · ×3 uses

```ts
export const USER_SETTINGS_CACHE_KEY
```

<a id="interface-showDerivedTheme"></a>

**`showDerivedTheme`** · `src/frontend/lib/theme/startupTheme.ts:21-27` · function · ×1 files · ×1 uses

```ts
export function showDerivedTheme(root: HTMLElement, theme: DerivedTheme | null)
```

Shows `theme` on `root` in place of the one before, null the app's own look.

<a id="interface-startupThemeScript"></a>

**`startupThemeScript`** · `src/frontend/lib/theme/startupTheme.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function startupThemeScript(): string
```

The inline script that shows the stored theme; dark without glass where none is stored.
