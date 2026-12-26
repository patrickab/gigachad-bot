# `src/frontend/features/pi/PiWorkspacePicker.tsx`

Project dropdown of an empty chat's composer: picks the folder in which the first message starts an agent thread.

Choosing a folder turns a plain chat into a coding session there; None keeps it a plain chat. Hovering a folder lists its newest sessions beside the menu, so the user can reopen one instead of starting another.

Consumes:
- The session list, whose rows decide which folders count as used and in what order
- The checkouts known to the backend and the paths of the file mounts, which together are the folders on offer
- Host access: without it the picker renders nothing

Provides:
- The chosen folder path, or null for a plain chat, through its change callback
- The ranking of start folders: most recently used first, then by name

Invariants:
- The hover menu is portalled into the popover's panel, so a press on it counts as inside the popover
- Clicks in the hover menu must not propagate: React would pass them to the row under it, which picks its folder

State:
- Query, hovered row, mounts and the unfolded state of unused folders live in the component only; mounts are read again on every opening

Facts:
- Any listed folder can be picked: neither the picker nor the chat tab that takes the choice checks whether a thread can start there; a refused start shows as an error in the new thread's tab
- A session in a worktree counts as use of the checkout the worktree belongs to
- Folders without a session hide behind a chevron row, but a search covers them too
- Row ages are measured from the last time the mount read settled, not from a running clock

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](HostPicker.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/fuzzy.ts`](../../lib/fuzzy.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiWorkspacePicker`](#interface-PiWorkspacePicker) | function | ×2 | ×2 | Dropdown that picks the directory a Pi session starts in, `None` is a plain chat. | `src/frontend/features/pi/PiWorkspacePicker.tsx:70-206` |
| [`PiStartDirectory`](#interface-PiStartDirectory) | interface | ×0 | ×0 | A directory a Pi session can be asked to start in, with the newest session that ran in it or below it. | `src/frontend/features/pi/PiWorkspacePicker.tsx:21-25` |
| [`piStartDirectories`](#interface-piStartDirectories) | function | ×0 | ×0 | Directories a Pi session can start in: every checkout under `~/git` and every file mount, the most recently used first,… | `src/frontend/features/pi/PiWorkspacePicker.tsx:44-60` |

<a id="interface-PiWorkspacePicker"></a>

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:70-206` · function · ×2 files · ×2 uses

```tsx
export function PiWorkspacePicker({ folder, onChange, onOpenThread }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenThread: (thread: ThreadSummary) => void
})
```

Dropdown that picks the directory a Pi session starts in, `None` is a plain chat.

- Lists the checkouts under `~/git` (`/api/pi/repos`) and the file mounts, the most recently used first by their coding sessions, searched with a fuzzy finder
- A row shows how long ago its newest session ran, hovering it lists its newest sessions beside the list, a click on one opens its thread (importing a file first)
- Picks any listed folder, the caller refuses one Pi cannot start in (a mount outside `~/git`)
- Hidden without host access, Pi needs it

<a id="interface-PiStartDirectory"></a>

**`PiStartDirectory`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:21-25` · interface · ×0 files · ×0 uses

```tsx
export interface PiStartDirectory
```

A directory a Pi session can be asked to start in, with the newest session that ran in it or below it.

<a id="interface-piStartDirectories"></a>

**`piStartDirectories`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:44-60` · function · ×0 files · ×0 uses

```tsx
export function piStartDirectories(repositories: readonly PiRepository[], mounts: readonly string[], sessions: readonly SessionRow[]): PiStartDirectory[]
```

Directories a Pi session can start in: every checkout under `~/git` and every file mount, the most recently used first, the rest by name.

- A checkout counts as used when a session ran in it, below it or in one of its worktrees, a mount when a session ran in it or below it
