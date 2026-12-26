# `src/frontend/features/settings/useModelSettings.tsx`

Holds the state of the "Manage models" view and saves its changes, with the line showing a failed save.

The model dropdown owns this state rather than the view itself, so the chosen tab, drafted defaults and the Pi catalog survive closing and reopening the view.

Consumes:
- The owner's functions that save providers and default models
- The backend's Pi catalog, which depends on the optional genai-host

Provides:
- Provider saves that answer whether they succeeded
- Default-model edits collected and saved once
- A re-read of the Pi catalog past the server's cache, which also replaces the shared `piCatalogResource`

State:
- Unsaved default-model edits wait in a ref until the dropdown closes

Facts:
- Only closing the dropdown saves the drafted defaults; Escape and the back button leave the view without saving them yet
- The Pi catalog is read when the view first opens, not on mount, so that chat views do not probe genai-host; a failed first read only hides the Pi section, a failed re-read keeps the old catalog and shows the error

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/ModelDropdown.tsx`](ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](ModelSettingsPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelSettingsError`](#interface-ModelSettingsError) | function | ×2 | ×2 | Save error line shown under the selector and the admin view. | `src/frontend/features/settings/useModelSettings.tsx:57-59` |
| [`ModelSettings`](#interface-ModelSettings) | type | ×1 | ×1 | Admin view state shared by the dropdown (open/close, error line) and the panel. | `src/frontend/features/settings/useModelSettings.tsx:54` |
| [`useModelSettings`](#interface-useModelSettings) | function | ×1 | ×1 | State of the model admin view, kept for the whole dropdown lifetime so the tab, draft defaults and Pi catalog survive… | `src/frontend/features/settings/useModelSettings.tsx:14-51` |

<a id="interface-ModelSettingsError"></a>

**`ModelSettingsError`** · `src/frontend/features/settings/useModelSettings.tsx:57-59` · function · ×2 files · ×2 uses

```tsx
export function ModelSettingsError({ error }: { error: string | null })
```

Save error line shown under the selector and the admin view.

<a id="interface-ModelSettings"></a>

**`ModelSettings`** · `src/frontend/features/settings/useModelSettings.tsx:54` · type · ×1 files · ×1 uses

```tsx
export type ModelSettings
```

Admin view state shared by the dropdown (open/close, error line) and the panel.

<a id="interface-useModelSettings"></a>

**`useModelSettings`** · `src/frontend/features/settings/useModelSettings.tsx:14-51` · function · ×1 files · ×1 uses

```tsx
export function useModelSettings(onProvidersChange: (providers: ModelProvider[]) => Promise<void>, onDefaultsChange: (defaults: ModelDefaults) => Promise<void>)
```

State of the model admin view, kept for the whole dropdown lifetime so the tab, draft defaults and Pi catalog survive closing it.
