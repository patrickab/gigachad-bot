# `src/frontend/features/factory/FactorySettingsDialog.tsx`

Dialog for a repository's factory settings: rounds, preview, model per tier, tier per agent role

Shows which models the factory's agents run on in a repository, and edits the user's list of models the factory may use at all. Saving the repository's settings fails: the factory refuses every `settings.set` and takes them only from the `settings` section of the `factory.yaml` committed on the default branch. A tier (mini, small, big, huge) names a model size; each agent role is assigned a tier. The new-task dialog borrows its model options and loaders.

Consumes:
- Factory commands `settings.get`, `settings.set`, `models.get` and `models.set`
- The factory's own action schema for `settings.set`: which keys it declares and the bounds of the round count
- The gateway's model catalogue, which supplies the models that can be added

Provides:
- Model select options that keep a chosen model selectable, marked, when it is not on the factory models list
- Loading of a repository's settings and of the factory models list for other factory dialogs

Invariants:
- An empty select value means the factory's default and is never written, so the repository keeps following the defaults
- Rounds and preview are sent only when the repository already held them or the user changed them
- Saving stays disabled until the settings and the action schema are loaded

State:
- The draft is reloaded on every opening, so a discarded edit does not linger

Facts:
- The factory models list is shared by every repository, although the dialog belongs to one
- A changed models list is saved before the settings: a refused settings save leaves the new list in place
- Stored keys the schema does not declare are left out of the settings Save sends
- In a coder tier list only the members and the last entry matter: the last one is the default tier

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Field.tsx`](../../components/ui/Field.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/features/factory/styles.ts`](styles.ts.md)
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
| [`FactorySettingsDialog`](#interface-FactorySettingsDialog) | function | ×1 | ×1 | Modal that edits the factory settings of the repo at path `repo` (rounds, preview, a model per tier and a tier per… | `src/frontend/features/factory/FactorySettingsDialog.tsx:223-352` |
| [`NO_FACTORY_MODELS`](#interface-NO_FACTORY_MODELS) | constant | ×1 | ×1 | Where a task would start while the factory models list is empty: the core refuses it. | `src/frontend/features/factory/FactorySettingsDialog.tsx:80` |
| [`agentModelOptions`](#interface-agentModelOptions) | function | ×1 | ×1 | Options of an agent's model select: `fallback` for no model (the value ""), then the factory models list. A `selected`… | `src/frontend/features/factory/FactorySettingsDialog.tsx:86-90` |
| [`loadFactoryModels`](#interface-loadFactoryModels) | function | ×1 | ×1 | The user's factory models through the core: the only models a task may use. | `src/frontend/features/factory/FactorySettingsDialog.tsx:75-77` |
| [`loadRepoSettings`](#interface-loadRepoSettings) | function | ×1 | ×1 | The repo's settings through the core. | `src/frontend/features/factory/FactorySettingsDialog.tsx:93-95` |
| [`SwitchChoice`](#interface-SwitchChoice) | function | ×0 | ×0 | A labelled on/off choice of the factory dialogs, the app's `Switch`. | `src/frontend/features/factory/FactorySettingsDialog.tsx:179-186` |
| [`factoryModelIds`](#interface-factoryModelIds) | function | ×0 | ×0 | Every model of the chat model selector the gateway serves, sorted, as the `&lt;provider>/&lt;id>` Pi's registry resolves:… | `src/frontend/features/factory/FactorySettingsDialog.tsx:67-72` |
| [`maxRoundsLimits`](#interface-maxRoundsLimits) | function | ×0 | ×0 | The bounds of `maxRounds` the core's `settings.set` declares, none while unknown. | `src/frontend/features/factory/FactorySettingsDialog.tsx:103-106` |

<a id="interface-FactorySettingsDialog"></a>

**`FactorySettingsDialog`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:223-352` · function · ×1 files · ×1 uses

```tsx
export function FactorySettingsDialog({ repo, open, onClose }: { repo: string; open: boolean; onClose: () => void })
```

Modal that edits the factory settings of the repo at path `repo` (rounds, preview, a model per
tier and a tier per role, each at the factory's default or the repository's own) and the user's factory models list, which every repo shares: Save stores a changed list before the settings.

<a id="interface-NO_FACTORY_MODELS"></a>

**`NO_FACTORY_MODELS`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:80` · constant · ×1 files · ×1 uses

```tsx
export const NO_FACTORY_MODELS
```

Where a task would start while the factory models list is empty: the core refuses it.

<a id="interface-agentModelOptions"></a>

**`agentModelOptions`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:86-90` · function · ×1 files · ×1 uses

```tsx
export function agentModelOptions(fallback: string, models: readonly string[], selected: string): { value: string; label: string }[]
```

Options of an agent's model select: `fallback` for no model (the value ""), then the factory models list. A `selected`
model that is not on the list stays selectable, marked.

<a id="interface-loadFactoryModels"></a>

**`loadFactoryModels`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:75-77` · function · ×1 files · ×1 uses

```tsx
export async function loadFactoryModels(): Promise<string[]>
```

The user's factory models through the core: the only models a task may use.

<a id="interface-loadRepoSettings"></a>

**`loadRepoSettings`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:93-95` · function · ×1 files · ×1 uses

```tsx
export function loadRepoSettings(repo: string): Promise<FactoryRepoSettings>
```

The repo's settings through the core.

<a id="interface-SwitchChoice"></a>

**`SwitchChoice`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:179-186` · function · ×0 files · ×0 uses

```tsx
export function SwitchChoice({ label, checked, disabled, onChange }: { label: string; checked: boolean; disabled?: boolean; onChange: (checked: boolean) => void })
```

A labelled on/off choice of the factory dialogs, the app's `Switch`.

<a id="interface-factoryModelIds"></a>

**`factoryModelIds`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:67-72` · function · ×0 files · ×0 uses

```tsx
export function factoryModelIds(catalog: ModelsResponse | null): string[]
```

Every model of the chat model selector the gateway serves, sorted, as the `<provider>/<id>` Pi's registry resolves: what the factory models list can add.

<a id="interface-maxRoundsLimits"></a>

**`maxRoundsLimits`** · `src/frontend/features/factory/FactorySettingsDialog.tsx:103-106` · function · ×0 files · ×0 uses

```tsx
export function maxRoundsLimits(actions: FactoryActions | null): { min?: number; max?: number }
```

The bounds of `maxRounds` the core's `settings.set` declares, none while unknown.
