# `src/frontend/components/ui/Switch.tsx`

The app's on/off switch for settings.

Provides:
- A labelled switch whose state the owner holds; toggling only notifies

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](../../features/factory/panel/BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](../../features/factory/panel/setup/FactorySetupForm.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../../features/settings/ServerAddress.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/settings/VaultAccessWindow.tsx`](../../features/settings/VaultAccessWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Switch`](#interface-Switch) | function | ×6 | ×6 |  | `src/frontend/components/ui/Switch.tsx:6-22` |

<a id="interface-Switch"></a>

**`Switch`** · `src/frontend/components/ui/Switch.tsx:6-22` · function · ×6 files · ×6 uses

```tsx
export function Switch({ label, checked, onToggle, disabled = false }: { label: string; checked: boolean; onToggle: () => void; disabled?: boolean })
```
