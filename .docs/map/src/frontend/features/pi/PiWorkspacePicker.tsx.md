# `src/frontend/features/pi/PiWorkspacePicker.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/pi/sessionStore.ts`](sessionStore.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/fuzzy.ts`](../../lib/fuzzy.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiWorkspacePicker`](#interface-PiWorkspacePicker) | function | ×1 | ×1 | Dropdown that picks the directory a chat's first message starts a Pi session in, `None` keeps a plain chat. | `src/frontend/features/pi/PiWorkspacePicker.tsx:64-201` |
| [`PiStartDirectory`](#interface-PiStartDirectory) | interface | ×0 | ×0 | A directory a Pi session can be asked to start in, with the newest coding session that ran in it or below it. | `src/frontend/features/pi/PiWorkspacePicker.tsx:19-23` |
| [`piStartDirectories`](#interface-piStartDirectories) | function | ×0 | ×0 | Directories a chat's first message can start a Pi session in: every checkout under `~/git` and every file mount, the… | `src/frontend/features/pi/PiWorkspacePicker.tsx:38-54` |

<a id="interface-PiWorkspacePicker"></a>

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:64-201` · function · ×1 files · ×1 uses

```tsx
export function PiWorkspacePicker({ folder, onChange, onOpenSession }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenSession: (session: PiSessionInfo, repo: string | null) => void
})
```

Dropdown that picks the directory a chat's first message starts a Pi session in, `None` keeps a plain chat.

- Lists the checkouts under `~/git` (`/api/pi/repos`) and the file mounts, the most recently used first by their coding sessions, searched with a fuzzy finder
- A row shows how long ago its newest coding session ran, hovering it lists its newest sessions beside the list, a click on one opens it
- Picks any listed folder, the caller refuses one Pi cannot start in (a mount outside `~/git`)
- Hidden without host access, Pi needs it

<a id="interface-PiStartDirectory"></a>

**`PiStartDirectory`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:19-23` · interface · ×0 files · ×0 uses

```tsx
export interface PiStartDirectory
```

A directory a Pi session can be asked to start in, with the newest coding session that ran in it or below it.

<a id="interface-piStartDirectories"></a>

**`piStartDirectories`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:38-54` · function · ×0 files · ×0 uses

```tsx
export function piStartDirectories(repositories: readonly PiRepository[], mounts: readonly string[], sessions: readonly PiSessionInfo[]): PiStartDirectory[]
```

Directories a chat's first message can start a Pi session in: every checkout under `~/git` and every file mount, the most recently used first, the rest by name.

- A checkout counts as used when a session ran in it, below it or in one of its worktrees, a mount when a session ran in it or below it
