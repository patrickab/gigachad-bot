# `src/frontend/features/factory/FactorySettingsDialog.tsx`

Dialog that shows a repository's factory settings read-only and edits the user's list of factory models

Shows which models the factory's agents run on in a repository, where these settings are committed, and edits the user's list of models the factory may use at all. A repository's settings change only by a commit of its `factory.yaml` on the default branch, so the dialog does not edit them. A tier (mini, small, big, huge) names a model size; each agent role is assigned a tier. The new-task dialog borrows its model options and loaders.

Consumes:
- Factory commands `settings.get`, `models.get` and `models.set`
- The `source` of `settings.get`: file, branch and commit, null when the default branch has no `factory.yaml`
- The gateway's model catalogue, which supplies the models that can be added

Provides:
- Model select options that keep a chosen model selectable, marked, when it is not on the factory models list
- Loading of a repository's settings and of the factory models list for other factory dialogs

Invariants:
- Save sends the models list only when it differs from the loaded one; a list that failed to load is never sent
- A refused save keeps the dialog open with the error

State:
- Settings and models list are reloaded on every opening, so a discarded edit does not linger

Facts:
- The factory models list is shared by every repository, although the dialog belongs to one
- The core refuses every `settings.set`: an editable repository setting here could not be saved
- A value the repository does not store is marked `(default)`

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Field.tsx`](../../components/ui/Field.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](NewTaskDialog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactorySettingsDialog`](#interface-FactorySettingsDialog) | function | ×1 | ×1 | `onEditConfig` opens the form that changes the repository's settings. | `src/frontend/features/factory/FactorySettingsDialog.tsx:132-187` |
| [`NO_FACTORY_MODELS`](#interface-NO_FACTORY_MODELS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/FactorySettingsDialog.tsx:43` |
| [`agentModelOptions`](#interface-agentModelOptions) | function | ×1 | ×1 | `fallback` for no model (the value ""), then `models`; a `selected` model that is not among them stays, marked. | `src/frontend/features/factory/FactorySettingsDialog.tsx:46-50` |
| [`loadFactoryModels`](#interface-loadFactoryModels) | function | ×1 | ×1 | The only models a task may use. | `src/frontend/features/factory/FactorySettingsDialog.tsx:39-41` |
| [`loadRepoSettings`](#interface-loadRepoSettings) | function | ×1 | ×1 |  | `src/frontend/features/factory/FactorySettingsDialog.tsx:52-54` |
| [`factoryModelIds`](#interface-factoryModelIds) | function | ×0 | ×0 | The models the factory models list can hold: those of the chat's model selector, sorted, as `&lt;provider>/&lt;id>`. | `src/frontend/features/factory/FactorySettingsDialog.tsx:32-36` |

<a id="interface-FactorySettingsDialog"></a>

**`FactorySettingsDialog`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:132-187` · function · ×1 files · ×1 uses

```tsx
export function FactorySettingsDialog({ repo, open, onClose, onEditConfig }: { repo: string; open: boolean; onClose: () => void; onEditConfig: () => void })
```

`onEditConfig` opens the form that changes the repository's settings.

<a id="interface-NO_FACTORY_MODELS"></a>

**`NO_FACTORY_MODELS`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:43` · constant · ×1 files · ×1 uses

```tsx
export const NO_FACTORY_MODELS
```

<a id="interface-agentModelOptions"></a>

**`agentModelOptions`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:46-50` · function · ×1 files · ×1 uses

```tsx
export function agentModelOptions(fallback: string, models: readonly string[], selected: string): { value: string; label: string }[]
```

`fallback` for no model (the value ""), then `models`; a `selected` model that is not among them stays, marked.

<a id="interface-loadFactoryModels"></a>

**`loadFactoryModels`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:39-41` · function · ×1 files · ×1 uses

```tsx
export async function loadFactoryModels(): Promise<string[]>
```

The only models a task may use.

<a id="interface-loadRepoSettings"></a>

**`loadRepoSettings`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:52-54` · function · ×1 files · ×1 uses

```tsx
export function loadRepoSettings(repo: string): Promise<FactoryRepoSettings>
```

<a id="interface-factoryModelIds"></a>

**`factoryModelIds`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:32-36` · function · ×0 files · ×0 uses

```tsx
export function factoryModelIds(catalog: ModelsResponse | null): string[]
```

The models the factory models list can hold: those of the chat's model selector, sorted, as `<provider>/<id>`.
