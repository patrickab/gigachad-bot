# `src/frontend/features/settings/ThemeSection.tsx`

The theme part of the settings menu: presets, accent colour and surface brightness, previewed on the whole app.

Consumes:
- The `custom_theme` user setting, where null means the app's own look
- The custom-theme library, which applies a theme to the page and computes its colours

Provides:
- The theme section, which also holds the light/dark toggle and a button that shows the default look while held

Invariants:
- A change is applied at once and stored after 400 ms of rest, when the section unmounts or when the page is hidden
- Holding the compare button saves a pending change first, else the save during the hold shows the theme again

State:
- The unsaved draft theme, in component state and refs

Facts:
- Surface levels are kept apart for light and dark mode; hue, chroma and tint are shared
- Picking a hue while the accent is off turns it on with the pastel chroma
- A compare button unmounted while held puts the theme back

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/palette.ts`](../../lib/palette.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/theme/customTheme.ts`](../../lib/theme/customTheme.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/SettingsMenu.tsx`](SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThemeSection`](#interface-ThemeSection) | function | ×1 | ×1 |  | `src/frontend/features/settings/ThemeSection.tsx:158-202` |
| [`ThemeSliders`](#interface-ThemeSliders) | function | ×1 | ×1 |  | `src/frontend/features/settings/ThemeSection.tsx:204-240` |
| [`scrollIntoView`](#interface-scrollIntoView) | constant | ×1 | ×1 |  | `src/frontend/features/settings/ThemeSection.tsx:22` |
| [`useThemeDraft`](#interface-useThemeDraft) | function | ×1 | ×1 | The theme while it is changed; `ThemeSection` and `ThemeSliders` share one. | `src/frontend/features/settings/ThemeSection.tsx:25-50` |

<a id="interface-ThemeSection"></a>

**`ThemeSection`** · `src/frontend/features/settings/ThemeSection.tsx:158-202` · function · ×1 files · ×1 uses

```tsx
export function ThemeSection({ draft: { theme: custom, changeTheme: change, saveNow: save } }: { draft: ThemeDraft })
```

<a id="interface-ThemeSliders"></a>

**`ThemeSliders`** · `src/frontend/features/settings/ThemeSection.tsx:204-240` · function · ×1 files · ×1 uses

```tsx
export function ThemeSliders({ draft: { theme: custom, changeTheme: change } }: { draft: ThemeDraft })
```

<a id="interface-scrollIntoView"></a>

**`scrollIntoView`** · `src/frontend/features/settings/ThemeSection.tsx:22` · constant · ×1 files · ×1 uses

```tsx
export const scrollIntoView
```

<a id="interface-useThemeDraft"></a>

**`useThemeDraft`** · `src/frontend/features/settings/ThemeSection.tsx:25-50` · function · ×1 files · ×1 uses

```tsx
export function useThemeDraft()
```

The theme while it is changed; `ThemeSection` and `ThemeSliders` share one.
