# `src/frontend/features/factory/panel/setup`

The form in which the user sets up a repository's `factory.yaml`, the settings file of the agent factory.

The factory screens and the coding-agent tab use it, as a window over the page or as a question to answer before a session starts. The factory's answer says which fields the form has, in which groups, and which are main keys; the form shows the main keys first and the others in collapsed groups.

FactorySetupDialog.tsx puts FactorySetupForm.tsx in the window; the form asks setupValues.ts what each field shows for the file's value and what it sends when changed, and commandLines.ts turns the file's commands (lists of arguments) into editable lines of text and back. A caller that asks first checks through useSetupQuestion.ts whether the user put the question off for this repository; if not, it waits there until the user saved the form, put it off or closed it.

## Where to change

- How a kind of field is drawn, what it shows and what it sends (which keys and groups exist is set by the agent factory, outside this directory): `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`, `src/frontend/features/factory/panel/setup/setupValues.ts`
- How a typed command line is split into arguments, such as quoting: `src/frontend/features/factory/panel/setup/commandLines.ts`

## Parent

- [`src/frontend/features/factory/panel/`](../panel.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`FactorySetupDialog.tsx`](setup/FactorySetupDialog.tsx.md) | Floating window holding the form that sets up a repository's `factory.yaml` |
| [`FactorySetupForm.tsx`](setup/FactorySetupForm.tsx.md)     | Form for a repository's `factory.yaml`, the settings file of the agent factory |
| [`commandLines.ts`](setup/commandLines.ts.md)               | Converts `factory.yaml` command lists to editable lines of text and back |
| [`setupValues.ts`](setup/setupValues.ts.md)                 | Translates between `factory.yaml` values and what the setup form's fields show and send |
| [`useSetupQuestion.ts`](setup/useSetupQuestion.ts.md)       | Asks the user to set up the factory before a session starts and waits for the answer |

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
| [`FactorySetupDialog`](setup/FactorySetupDialog.tsx.md#interface-FactorySetupDialog) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` |
| [`FactorySetupForm`](setup/FactorySetupForm.tsx.md#interface-FactorySetupForm) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` |
| [`useSetupQuestion`](setup/useSetupQuestion.ts.md#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-38` |

**`FactorySetupDialog`** · `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` · function · ×3 files · ×3 uses

```tsx
export function FactorySetupDialog({ repo, open, onClose, onSaved, dismiss }: FactorySetupDialogProps)
```

**`FactorySetupForm`** · `src/frontend/features/factory/panel/setup/FactorySetupForm.tsx:30-39` · function · ×1 files · ×1 uses

```tsx
export function FactorySetupForm({ repo, onSaved, dismiss }: FactorySetupFormProps)
```

**`useSetupQuestion`** · `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-38` · function · ×1 files · ×1 uses

```ts
export function useSetupQuestion(repo: string)
```
