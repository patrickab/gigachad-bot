# `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`

Form for a repository's `factory.yaml`, the settings file of the agent factory

Main keys show first, the others in collapsed groups. Saving sends the changed fields to the factory, which writes and commits the file.

Consumes:
- The factory actions `config.form` (fields with their controls, help and current values) and `config.save`

Provides:
- A form drawn from the factory's field list, so a new key of a known control needs no change here
- A save that reports a failure at its field and opens that field's group

Invariants:
- Only fields the user edited are sent as changes
- Save is disabled when the factory blocks it or the file is no valid YAML

State:
- Edited inputs, the failure and open groups, in component state

Facts:
- The text read with the form is sent back on save
- It warns of uncommitted changes, which saving commits too, and of unpushed commits that a first push takes along

## Directory

- [`src/frontend/features/factory/panel/setup/`](../setup.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../../../components/ui/Switch.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../../../components/ui/controlClasses.ts.md)
- [`src/frontend/features/factory/panel/setup/setupValues.ts`](setupValues.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](../../FactoryBoard.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx`](FactorySetupDialog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactorySetupForm`](#interface-FactorySetupForm) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` |

<a id="interface-FactorySetupForm"></a>

**`FactorySetupForm`** · `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` · function · ×2 files · ×2 uses

```tsx
export function FactorySetupForm({ repo, onSaved, dismiss }: FactorySetupFormProps)
```
