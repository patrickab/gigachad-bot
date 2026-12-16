# `src/frontend/features/settings/ModelSettingsPanel.tsx`

?

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](useModelSettings.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelSettingsPanel`](#interface-ModelSettingsPanel) | function | ×0 | ×0 | Provider/model admin view of the model dropdown: providers, Pi picks and default models. | `src/frontend/features/settings/ModelSettingsPanel.tsx:12-27` |

<a id="interface-ModelSettingsPanel"></a>

**`ModelSettingsPanel`** · `src/frontend/features/settings/ModelSettingsPanel.tsx:12-27` · function · ×0 files · ×0 uses

```tsx
export function ModelSettingsPanel({ settings, models, choices }: { settings: ModelSettings; models: ModelsResponse; choices: string[] })
```

Provider/model admin view of the model dropdown: providers, Pi picks and default models.
