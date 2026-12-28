# `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`

The form of a repository's `factory.yaml`: the main keys first, the others in collapsed groups; a field's error opens…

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
