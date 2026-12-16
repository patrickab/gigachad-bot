# `src/frontend/components/ui/Field.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Field`](#interface-Field) | function | ×3 | ×26 | Labelled form control: a small caption above `children`. | `src/frontend/components/ui/Field.tsx:11-19` |

<a id="interface-Field"></a>

**`Field`** · `src/frontend/components/ui/Field.tsx:11-19` · function · ×3 files · ×26 uses

```tsx
export function Field({ label, children, compact = false }: { label: string; children: ReactNode; compact?: boolean })
```

Labelled form control: a small caption above `children`.
