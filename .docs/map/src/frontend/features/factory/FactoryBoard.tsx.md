# `src/frontend/features/factory/FactoryBoard.tsx`

The factory board: a repository's tasks as cards in state columns, with a resizable column gap.

ColumnGap is a draggable and keyboard-adjustable separator; its drag runs through lib/pointer capturePointerDrag with the col-resize page cursor, reports the live gap through onDrag and stores it once released.

Consumes:
- lib/pointer capturePointerDrag
- lib/utils cn and errorMessage
- ApiError for forceWouldAllow
- useStoredJson for the device's column gap

Provides:
- FactoryBoard
- formatAge

Invariants:
- On a drag's end ColumnGap calls onChange(final gap) then onDrag(null); an unmount mid-drag only stops the drag

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/BoardColumn.tsx`](../../components/ui/BoardColumn.tsx.md)
- [`src/frontend/components/ui/ElevatedContainer.tsx`](../../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/factory/ConfigDraft.tsx`](ConfigDraft.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/WaveTree.tsx`](WaveTree.tsx.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/features/factory/styles.ts`](styles.ts.md)
- [`src/frontend/features/factory/usage.ts`](usage.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](waveTree.ts.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../navigation/TopBarSlots.tsx.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/hooks/useStoredJson.ts`](../../hooks/useStoredJson.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/pointer.ts`](../../lib/pointer.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/FactorySurface.tsx`](FactorySurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryBoard`](#interface-FactoryBoard) | function | ×1 | ×1 | Kanban board of the tasks of the repo at path `repo`: what waits on the user first, then what runs, then what is… | `src/frontend/features/factory/FactoryBoard.tsx:261-466` |
| [`formatAge`](#interface-formatAge) | function | ×0 | ×0 | Age of a task as the card shows it: minutes under an hour, hours under a day, days under a week, then weeks. | `src/frontend/features/factory/FactoryBoard.tsx:120-127` |

<a id="interface-FactoryBoard"></a>

**`FactoryBoard`** · `src/frontend/features/factory/FactoryBoard.tsx:261-466` · function · ×1 files · ×1 uses

```tsx
export function FactoryBoard({ repo, tasks, waves, error, refresh, onOpenTask, onOpenSession }: {
  repo: string
  tasks: FactoryTask[]
  waves: FactoryWave[]
  /** Why the last read of the tasks failed, null when it did not. */
  error: string | null
  /** Read the tasks again, after a change this board made. */
  refresh: () => Promise<void>
  onOpenTask: (taskId: string) => void
  /** Opens a Pi session (a wave's supervisor or reviewer) in the workspace. */
  onOpenSession: (sessionId: string) => void
})
```

Kanban board of the tasks of the repo at path `repo`: what waits on the user first, then what runs, then what is
finished. A wave is a container in the column of its stage holding its done tasks (`WaveContainers`); its other tasks
are cards in the columns of their states, naming the wave.

<a id="interface-formatAge"></a>

**`formatAge`** · `src/frontend/features/factory/FactoryBoard.tsx:120-127` · function · ×0 files · ×0 uses

```tsx
export function formatAge(createdAt: string, now = Date.now()): string
```

Age of a task as the card shows it: minutes under an hour, hours under a day, days under a week, then weeks.
