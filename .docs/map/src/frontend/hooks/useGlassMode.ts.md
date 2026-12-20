# `src/frontend/hooks/useGlassMode.ts`

Glass mode: the `glass` class on `<html>`, remembered under its storage key for the next visit.

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useThemeName.ts`](useThemeName.ts.md)
- [`src/frontend/lib/storage.ts`](../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/settings/SettingsMenu.tsx`](../features/settings/SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`setGlassMode`](#interface-setGlassMode) | function | ×1 | ×1 | Turn glass mode on or off: the `glass` class on `&lt;html>` (globals.css, "GLASS"), remembered for the next visit. | `src/frontend/hooks/useGlassMode.ts:11-14` |
| [`useGlassMode`](#interface-useGlassMode) | function | ×1 | ×1 | Whether glass mode is on, read from the `&lt;html>` class, which the layout's startup script sets before hydration. | `src/frontend/hooks/useGlassMode.ts:17-19` |

<a id="interface-setGlassMode"></a>

**`setGlassMode`** · `src/frontend/hooks/useGlassMode.ts:11-14` · function · ×1 files · ×1 uses

```ts
export function setGlassMode(on: boolean): void
```

Turn glass mode on or off: the `glass` class on `<html>` (globals.css, "GLASS"), remembered for the next visit.

<a id="interface-useGlassMode"></a>

**`useGlassMode`** · `src/frontend/hooks/useGlassMode.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function useGlassMode(): boolean
```

Whether glass mode is on, read from the `<html>` class, which the layout's startup script sets before hydration.
