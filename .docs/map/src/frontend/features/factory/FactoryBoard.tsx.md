# `src/frontend/features/factory/FactoryBoard.tsx`

Board of a repository's factory tasks and waves in the columns Working, Merging and Finished

The overview screen of the agent factory for one repository: what waits on the user, what runs, what merges and what is finished. From here the user starts, deletes and archives tasks and opens the settings. A wave (a group of tasks reviewed and merged together) is drawn as a container holding its done tasks; its other tasks are cards of their own naming the wave.

Consumes:
- Rows of the tasks and waves from the owner, which keeps them current; columns, counts, spend and archive come from rows alone
- Factory commands `config.get` and `tasks.remove`
- Each task's list of accepted actions, which decides whether Delete shows
- The repository's whole task history, read only after "Show all" was pressed

Provides:
- Reports which task or agent session the user wants to open; the owner navigates

Invariants:
- Each task appears once: a done task of a listed wave only inside the wave's container, every other task only as a card
- Without a `factory.yaml` the columns are hidden and no task can be started

State:
- Archived task ids are kept per repository in stored JSON under `gigachad:factory-archived:<repo>`; the factory knows nothing of them
- The column gap is one stored device setting; a drag writes it when released, the arrow, Home and End keys write it with each press

Facts:
- A card's age follows its own minute timer: a task read that answers the same as before renders nothing
- Deleting asks first; a refusal that carries `force` leads to a second question that drops unmerged work, any other refusal shows as an error
- The question promises a revert only for a merged done task without a wave; the backend refuses to delete a wave's merged task, and that refusal shows as the error
- A task of an older factory has no `wave` field at all, hence the loose null check
- The waiting block at the top of Working also holds refused starts and blocked or interrupted waves
- Finished tasks inside a wave container cannot be archived
- Finished shows ten task cards until the user presses "Show all", which stays offered until then: only that read tells whether older tasks exist, so its number counts the known ones

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/BoardColumn.tsx`](../../components/ui/BoardColumn.tsx.md)
- [`src/frontend/components/ui/ElevatedContainer.tsx`](../../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/WaveTree.tsx`](WaveTree.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx`](panel/setup/FactorySetupDialog.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](panel/setup/FactorySetupForm.tsx.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/features/factory/usage.ts`](usage.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](waveTree.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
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
| [`FactoryBoard`](#interface-FactoryBoard) | function | ×1 | ×1 | Kanban board of the tasks of the repo at path `repo`: what waits on the user first, then what runs, then what is… | `src/frontend/features/factory/FactoryBoard.tsx:270-482` |
| [`formatAge`](#interface-formatAge) | function | ×0 | ×0 | Age of a task as the card shows it: minutes under an hour, hours under a day, days under a week, then weeks. | `src/frontend/features/factory/FactoryBoard.tsx:123-130` |

<a id="interface-FactoryBoard"></a>

**`FactoryBoard`** · `src/frontend/features/factory/FactoryBoard.tsx:270-482` · function · ×1 files · ×1 uses

```tsx
export function FactoryBoard({ repo, tasks: currentTasks, waves, error, refresh, onOpenTask, onOpenSession }: {
  repo: string
  tasks: FactoryTask[]
  waves: FactoryBoardWave[]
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

- `tasks` lacks the older finished ones: "Show all" reads them, and is offered until pressed, since only that read tells whether there are any

<a id="interface-formatAge"></a>

**`formatAge`** · `src/frontend/features/factory/FactoryBoard.tsx:123-130` · function · ×0 files · ×0 uses

```tsx
export function formatAge(createdAt: string, now = Date.now()): string
```

Age of a task as the card shows it: minutes under an hour, hours under a day, days under a week, then weeks.
