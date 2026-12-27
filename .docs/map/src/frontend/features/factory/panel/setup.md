# `src/frontend/features/factory/panel/setup`

?

## Parent

- [`src/frontend/features/factory/panel/`](../panel.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`FactorySetupDialog.tsx`](setup/FactorySetupDialog.tsx.md) | The setup form of a repository over the page: at the first session of a repository without a `factory.yaml`, and from… |
| [`FactorySetupForm.tsx`](setup/FactorySetupForm.tsx.md)     | The form of a repository's `factory.yaml` (`config.form`, `config.save`): every key the factory knows, the main ones… |
| [`commandLines.ts`](setup/commandLines.ts.md)               | Commands of `factory.yaml` (argv lists) as lines of text and back. Quotes and backslashes group words as in a shell;… |
| [`setupValues.ts`](setup/setupValues.ts.md)                 | The setup form's values: what a field shows for the file's value and what it sends when changed. |
| [`useSetupQuestion.ts`](setup/useSetupQuestion.ts.md)       | The setup form as a question before a session starts: `ask` waits until the user saved the form, put it off or closed… |

## Imports from

- [`src/frontend/components/ui/`](../../../components/ui.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/client/`](../../../lib/client.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/factory/`](../../factory.md)
- [`src/frontend/features/pi/`](../../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactorySetupDialog`](setup/FactorySetupDialog.tsx.md#interface-FactorySetupDialog) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:20-28` |
| [`FactorySetupForm`](setup/FactorySetupForm.tsx.md#interface-FactorySetupForm) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:28-37` |
| [`useSetupQuestion`](setup/useSetupQuestion.ts.md#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` |

**`FactorySetupDialog`** · `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:20-28` · function · ×3 files · ×3 uses

```tsx
export function FactorySetupDialog({ repo, open, onClose, onSaved, dismiss }: FactorySetupDialogProps)
```

**`FactorySetupForm`** · `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:28-37` · function · ×1 files · ×1 uses

```tsx
export function FactorySetupForm({ repo, onSaved, dismiss }: FactorySetupFormProps)
```

**`useSetupQuestion`** · `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` · function · ×1 files · ×1 uses

```ts
export function useSetupQuestion(repo: string)
```
