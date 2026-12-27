# `src/frontend/components/ui/Field.tsx`

A form control with a small caption above it, in a regular and a compact spacing.

Provides:
- The same caption look for dialog forms (regular) and dense popover panels (compact)

Facts:
- The caption is plain text, not tied to the control: the control needs its own accessible name

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/navigation/ClaudeApiKeyDialog.tsx`](../../features/navigation/ClaudeApiKeyDialog.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Field`](#interface-Field) | function | ×4 | ×14 | Labelled form control: a small caption above `children`. | `src/frontend/components/ui/Field.tsx:11-19` |

<a id="interface-Field"></a>

**`Field`** · `src/frontend/components/ui/Field.tsx:11-19` · function · ×4 files · ×14 uses

```tsx
export function Field({ label, children, compact = false }: { label: string; children: ReactNode; compact?: boolean })
```

Labelled form control: a small caption above `children`.
