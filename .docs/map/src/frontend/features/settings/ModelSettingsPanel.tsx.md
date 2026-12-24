# `src/frontend/features/settings/ModelSettingsPanel.tsx`

The "Manage models" view: add and remove model providers and models, pick Pi models, set the default models.

Shown inside the model dropdown in place of the pick list. Models from the user's Pi logins, subscription plans included, are added here with a click and join the same provider catalog as hand-entered ones; their row carries a source mark, by which the model dropdown splits it into one tab per login.

Consumes:
- The admin view's state and save functions, owned by the model dropdown
- The Pi catalog: whether genai-host is installed, whether its gateway answers, and the models of each login

Provides:
- Provider and model changes are saved at once, each as the complete new provider list

Invariants:
- All Pi picks share one provider row, found by its fixed label; the backend routes that row's prefix to genai-host's gateway
- Rows are keyed and patched by their exact label: the add form refuses a label that differs from an existing one only in case, the backend and the Pi row do not check that

Facts:
- The Pi section is hidden when genai-host is not installed or the catalog could not be read; installed but unreachable shows a start hint instead
- Default-model edits are only drafted here and saved when the dropdown closes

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
