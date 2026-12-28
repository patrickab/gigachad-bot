# `src/frontend/features/settings/MachinesWindow.tsx`

Window showing the user's network of machines and the settings of each.

The user sees which machines answer and sets what each may be used for.

Consumes:
- The backend's machine list, statuses and host routes

Provides:
- Editing and saving the whole machine list; a failed save takes the change back

Facts:
- A machine without a task gets no status probe, but every host is still asked whether its gigachad answers (`host_choices` in `src/lib/machine_sync/machines.py`)
- Statuses and hosts are read every 30 seconds while the page is visible, since remote machines send no notice

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](NetworkMap.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MachinesWindow`](#interface-MachinesWindow) | function | ×0 | ×0 |  | `src/frontend/features/settings/MachinesWindow.tsx:95-175` |

<a id="interface-MachinesWindow"></a>

**`MachinesWindow`** · `src/frontend/features/settings/MachinesWindow.tsx:95-175` · function · ×0 files · ×0 uses

```tsx
export function MachinesWindow({ onClose }: { onClose: () => void })
```
