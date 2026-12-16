# `src/frontend/features/settings/useModelSettings.tsx`

?

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/ModelDropdown.tsx`](ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](ModelSettingsPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelSettingsError`](#interface-ModelSettingsError) | function | ×2 | ×2 | Save error line shown under the selector and the admin view. | `src/frontend/features/settings/useModelSettings.tsx:47-49` |
| [`ModelSettings`](#interface-ModelSettings) | type | ×1 | ×1 | Admin view state shared by the dropdown (open/close, error line) and the panel. | `src/frontend/features/settings/useModelSettings.tsx:44` |
| [`useModelSettings`](#interface-useModelSettings) | function | ×1 | ×1 | State of the model admin view, kept for the whole dropdown lifetime so the tab, draft defaults and Pi catalog survive… | `src/frontend/features/settings/useModelSettings.tsx:13-41` |

<a id="interface-ModelSettingsError"></a>

**`ModelSettingsError`** · `src/frontend/features/settings/useModelSettings.tsx:47-49` · function · ×2 files · ×2 uses

```tsx
export function ModelSettingsError({ error }: { error: string | null })
```

Save error line shown under the selector and the admin view.

<a id="interface-ModelSettings"></a>

**`ModelSettings`** · `src/frontend/features/settings/useModelSettings.tsx:44` · type · ×1 files · ×1 uses

```tsx
export type ModelSettings
```

Admin view state shared by the dropdown (open/close, error line) and the panel.

<a id="interface-useModelSettings"></a>

**`useModelSettings`** · `src/frontend/features/settings/useModelSettings.tsx:13-41` · function · ×1 files · ×1 uses

```tsx
export function useModelSettings(onProvidersChange: (providers: ModelProvider[]) => Promise<void>, onDefaultsChange: (defaults: ModelDefaults) => Promise<void>)
```

State of the model admin view, kept for the whole dropdown lifetime so the tab, draft defaults and Pi catalog survive closing it.
