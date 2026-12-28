# `src/frontend/features/settings/ModelSettingsPanel.tsx`

The "Manage models" view: model providers and models, Pi picks with their sign-ins, and the default models.

Shown inside the model dropdown in place of the pick list. Models from the user's Pi logins, subscription plans included, are added here with a click and join the same provider catalog as hand-entered ones. The owner also signs in to, again and out of Pi's model providers here.

Consumes:
- The admin view's state and save functions, owned by the model dropdown
- The Pi catalog: whether genai-host is installed, whether its gateway answers, and the models of each login
- The logins of the kind `provider` with the shared control and dialog of `features/sign-in`, only for a login with host access

Provides:
- Provider and model changes are saved at once, each as the complete new provider list
- After a sign-in or sign-out the Pi catalog is read past the server's cache

Invariants:
- All Pi picks share one provider row, found by its source, else by the label "Pi"; the backend routes that row's prefix to genai-host's gateway
- Rows are keyed and patched by their exact label: the add form refuses a label that differs from an existing one only in case, the backend and the Pi row do not check that
- A login belongs to a catalog provider when its id is `provider:` plus the provider's id
- A newly created Pi row's label must equal `PROVIDER_LABEL` of `src/lib/model_access/pi_models.py`, by which the backend's provider store keys that row

Facts:
- The Pi section, sign-ins included, is hidden when genai-host is not installed or the catalog could not be read; installed but unreachable shows a start hint instead
- A provider signed in to without models in the catalog is listed after the others
- Default-model edits are only drafted here and saved when the dropdown closes

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](useModelSettings.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../sign-in/SignInControl.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/sign-in/loginsResource.ts`](../sign-in/loginsResource.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/usePreviewModels.ts`](../../hooks/usePreviewModels.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelSettingsPanel`](#interface-ModelSettingsPanel) | function | ×0 | ×0 | Provider/model admin view of the model dropdown: providers, Pi picks and default models. | `src/frontend/features/settings/ModelSettingsPanel.tsx:24-39` |

<a id="interface-ModelSettingsPanel"></a>

**`ModelSettingsPanel`** · `src/frontend/features/settings/ModelSettingsPanel.tsx:24-39` · function · ×0 files · ×0 uses

```tsx
export function ModelSettingsPanel({ settings, models, choices }: { settings: ModelSettings; models: ModelsResponse; choices: string[] })
```

Provider/model admin view of the model dropdown: providers, Pi picks and default models.
