# `src/frontend/features/settings/ParamSlider.tsx`

A labelled slider for whole-number settings, showing the current value.

Consumes:
- The `param-slider` style, which draws the filled part from the `--fill` variable set here

Provides:
- Whole-number values between the given limits, in steps of one

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imported by

- [`src/frontend/features/settings/SettingsMenu.tsx`](SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ParamSlider`](#interface-ParamSlider) | function | ×1 | ×2 | Labeled integer range input. | `src/frontend/features/settings/ParamSlider.tsx:13-32` |

<a id="interface-ParamSlider"></a>

**`ParamSlider`** · `src/frontend/features/settings/ParamSlider.tsx:13-32` · function · ×1 files · ×2 uses

```tsx
export function ParamSlider({ label, value, onChange, min, max }: ParamSliderProps)
```

Labeled integer range input.
