# `src/frontend/features/settings/SettingsMenu.tsx`

The sidebar's settings popover: system prompt, Deep Research tuning, display switches, the desktop app's server…

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Field.tsx`](../../components/ui/Field.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/settings/ParamSlider.tsx`](ParamSlider.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](ServerAddress.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useGlassMode.ts`](../../hooks/useGlassMode.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/config.ts`](../../lib/backend/config.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SettingsMenu`](#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:71-278` |

<a id="interface-SettingsMenu"></a>

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:71-278` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenPackages,
  models,
  researchEnabled,
}: SettingsMenuProps)
```
