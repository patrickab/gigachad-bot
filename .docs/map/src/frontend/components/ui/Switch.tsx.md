# `src/frontend/components/ui/Switch.tsx`

The app's on/off switch for settings.

Provides:
- A labelled switch whose state the owner holds; toggling only notifies

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../features/factory/panel/BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](../../features/factory/panel/setup/FactorySetupForm.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../../features/settings/ServerAddress.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Switch`](#interface-Switch) | function | ×5 | ×5 | An on/off switch. Off: a recessed track (paper under surface-elevated). On: a filled ink track with a paper knob,… | `src/frontend/components/ui/Switch.tsx:9-25` |

<a id="interface-Switch"></a>

**`Switch`** · `src/frontend/components/ui/Switch.tsx:9-25` · function · ×5 files · ×5 uses

```tsx
export function Switch({ label, checked, onToggle, disabled = false }: { label: string; checked: boolean; onToggle: () => void; disabled?: boolean })
```

An on/off switch. Off: a recessed track (paper under surface-elevated). On: a filled ink track with a paper knob,
readable in both themes.
