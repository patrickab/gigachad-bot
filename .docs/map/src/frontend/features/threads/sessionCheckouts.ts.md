# `src/frontend/features/threads/sessionCheckouts.ts`

Decides which checkout, folder and worktree an agent session is shown under, on desktop and phone.

Consumes:
- The backend's list of repositories under `/api/pi/repos`

Provides:
- One naming of a session's repository and worktree for sidebar, pickers and phone

Facts:
- Every component that mounts the repository read reads the list again; reads that overlap share one request
- The factory's numbered worktrees are never shown as a worktree name

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](../mobile/sessions/sessionEntries.ts.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../schedules/TaskForm.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePiRepositories`](#interface-usePiRepositories) | function | ×11 | ×13 | The checkouts under `~/git`, empty until read. | `src/frontend/features/threads/sessionCheckouts.ts:21-23` |
| [`piSessionRepository`](#interface-piSessionRepository) | function | ×10 | ×11 | The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows… | `src/frontend/features/threads/sessionCheckouts.ts:31-39` |
| [`piSessionFolder`](#interface-piSessionFolder) | function | ×2 | ×3 | The folder a session is shown under: the main checkout for one in a worktree, else its cwd. | `src/frontend/features/threads/sessionCheckouts.ts:56-59` |
| [`piSessionPlace`](#interface-piSessionPlace) | function | ×2 | ×2 | Where a session ran, as a list names it: its checkout and named worktree, else its folder. | `src/frontend/features/threads/sessionCheckouts.ts:62-67` |
| [`usePiRepositoriesRead`](#interface-usePiRepositoriesRead) | function | ×2 | ×2 | The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed. | `src/frontend/features/threads/sessionCheckouts.ts:15-18` |
| [`isSessionInside`](#interface-isSessionInside) | function | ×1 | ×1 | Whether `row`, resolved to its checkout `repository`, belongs to `directory`: its checkout (else its cwd) lies inside… | `src/frontend/features/threads/sessionCheckouts.ts:70-72` |
| [`piSessionWorktree`](#interface-piSessionWorktree) | function | ×1 | ×1 | Branch folder of a session that ran in a worktree of its own name, else null. | `src/frontend/features/threads/sessionCheckouts.ts:50-53` |
| [`piSessionsInside`](#interface-piSessionsInside) | function | ×1 | ×1 | Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it. | `src/frontend/features/threads/sessionCheckouts.ts:75-77` |

<a id="interface-usePiRepositories"></a>

**`usePiRepositories`** · `src/frontend/features/threads/sessionCheckouts.ts:21-23` · function · ×11 files · ×13 uses

```ts
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git`, empty until read.

<a id="interface-piSessionRepository"></a>

**`piSessionRepository`** · `src/frontend/features/threads/sessionCheckouts.ts:31-39` · function · ×10 files · ×11 uses

```ts
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`).

<a id="interface-piSessionFolder"></a>

**`piSessionFolder`** · `src/frontend/features/threads/sessionCheckouts.ts:56-59` · function · ×2 files · ×3 uses

```ts
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The folder a session is shown under: the main checkout for one in a worktree, else its cwd.

<a id="interface-piSessionPlace"></a>

**`piSessionPlace`** · `src/frontend/features/threads/sessionCheckouts.ts:62-67` · function · ×2 files · ×2 uses

```ts
export function piSessionPlace(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

Where a session ran, as a list names it: its checkout and named worktree, else its folder.

<a id="interface-usePiRepositoriesRead"></a>

**`usePiRepositoriesRead`** · `src/frontend/features/threads/sessionCheckouts.ts:15-18` · function · ×2 files · ×2 uses

```ts
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean }
```

The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed.

<a id="interface-isSessionInside"></a>

**`isSessionInside`** · `src/frontend/features/threads/sessionCheckouts.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function isSessionInside(row: SessionRow, repository: PiRepository | undefined, directory: string): boolean
```

Whether `row`, resolved to its checkout `repository`, belongs to `directory`: its checkout (else its cwd) lies inside it.

<a id="interface-piSessionWorktree"></a>

**`piSessionWorktree`** · `src/frontend/features/threads/sessionCheckouts.ts:50-53` · function · ×1 files · ×1 uses

```ts
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null
```

Branch folder of a session that ran in a worktree of its own name, else null.

<a id="interface-piSessionsInside"></a>

**`piSessionsInside`** · `src/frontend/features/threads/sessionCheckouts.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[]
```

Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it.
