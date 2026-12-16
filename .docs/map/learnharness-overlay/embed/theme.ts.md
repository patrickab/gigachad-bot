# `learnharness-overlay/embed/theme.ts`

?

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imported by

- [`learnharness-overlay/embed/bridge.tsx`](bridge.tsx.md)
- [`learnharness-overlay/embed/mode.tsx`](mode.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`THEME_STORAGE_KEY`](#interface-THEME_STORAGE_KEY) | constant | ×1 | ×1 | Last theme the shell set, so a reload paints in it before the shell's `hello` arrives (`EmbedMode`). | `learnharness-overlay/embed/theme.ts:4` |
| [`applyTheme`](#interface-applyTheme) | function | ×1 | ×2 | Show the shell's theme. LearnHarness is dark-only upstream (`&lt;html class="dark">`, its Tailwind `dark:` variant), light… | `learnharness-overlay/embed/theme.ts:14-21` |

<a id="interface-THEME_STORAGE_KEY"></a>

**`THEME_STORAGE_KEY`** · `learnharness-overlay/embed/theme.ts:4` · constant · ×1 files · ×1 uses

```ts
export const THEME_STORAGE_KEY
```

Last theme the shell set, so a reload paints in it before the shell's `hello` arrives (`EmbedMode`).

<a id="interface-applyTheme"></a>

**`applyTheme`** · `learnharness-overlay/embed/theme.ts:14-21` · function · ×1 files · ×2 uses

```ts
export function applyTheme(theme: LearnTheme, root: ThemeRoot = document.documentElement, storage: ThemeStorage | null = safeLocalStorage())
```

Show the shell's theme. LearnHarness is dark-only upstream (`<html class="dark">`, its Tailwind `dark:` variant),
light is that class removed. `custom/theme/` maps both onto the shell's palette.
