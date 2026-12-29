# `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx`

Floating window holding the form that sets up a repository's `factory.yaml`

Consumes:
- The setup form and the shared floating window

Provides:
- The form as a window, with a caller-chosen quiet button in place of Cancel

## Directory

- [`src/frontend/features/factory/panel/setup/`](../setup.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](FactorySetupForm.tsx.md)
- [`src/frontend/lib/paths.ts`](../../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](../../FactoryBoard.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/WorktreeNote.tsx`](../../../pi/WorktreeNote.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactorySetupDialog`](#interface-FactorySetupDialog) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` |

<a id="interface-FactorySetupDialog"></a>

**`FactorySetupDialog`** · `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` · function · ×3 files · ×3 uses

```tsx
export function FactorySetupDialog({ repo, open, onClose, onSaved, dismiss }: FactorySetupDialogProps)
```
