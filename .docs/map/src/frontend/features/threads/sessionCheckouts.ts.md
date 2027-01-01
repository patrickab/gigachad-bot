# `src/frontend/features/threads/sessionCheckouts.ts`

Decides which checkout, folder and worktree an agent session is shown under, on desktop and phone.

Consumes:
- The backend's list of repositories under `/api/pi/repos`, each with the folder that holds its worktrees

Provides:
- One naming of a session's repository and worktree for sidebar, pickers and phone

Facts:
- A worktree is found only in the folder its repository's entry names; the layout is not derived from the checkout's path here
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
- [`src/frontend/features/pi/OtherSessions.tsx`](../pi/OtherSessions.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/projectThread.ts`](../pi/projectThread.ts.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../schedules/TaskForm.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePiRepositories`](#interface-usePiRepositories) | function | ×14 | ×16 | The host's checkouts, empty until read. | `src/frontend/features/threads/sessionCheckouts.ts:19-21` |
| [`piSessionRepository`](#interface-piSessionRepository) | function | ×11 | ×13 | The checkout a session ran in, itself or in one of its worktrees; the deepest one, so `~` never shadows `~/git/x`. | `src/frontend/features/threads/sessionCheckouts.ts:24-33` |
| [`piSessionFolder`](#interface-piSessionFolder) | function | ×7 | ×8 | The folder a session is shown under: the main checkout for one in a worktree, else its cwd. | `src/frontend/features/threads/sessionCheckouts.ts:58-61` |
| [`usePiRepositoriesRead`](#interface-usePiRepositoriesRead) | function | ×3 | ×3 | The host's checkouts, empty until read; `isSettled` once a read answered or failed. | `src/frontend/features/threads/sessionCheckouts.ts:13-16` |
| [`piSessionPlace`](#interface-piSessionPlace) | function | ×2 | ×2 | Where a session ran, as a list names it: its checkout and named worktree, else its folder. | `src/frontend/features/threads/sessionCheckouts.ts:64-69` |
| [`isSessionInside`](#interface-isSessionInside) | function | ×1 | ×1 | Whether the checkout of `row`, or its cwd without one, lies inside `directory`. | `src/frontend/features/threads/sessionCheckouts.ts:72-74` |
| [`piSessionCheckout`](#interface-piSessionCheckout) | function | ×1 | ×1 | The top folder of the checkout or worktree a session works in, its cwd outside of any. | `src/frontend/features/threads/sessionCheckouts.ts:50-55` |
| [`piSessionWorktree`](#interface-piSessionWorktree) | function | ×1 | ×1 | The worktree a session ran in, null in the checkout itself and in a numbered worktree of the factory. | `src/frontend/features/threads/sessionCheckouts.ts:44-47` |
| [`piSessionsInside`](#interface-piSessionsInside) | function | ×1 | ×1 |  | `src/frontend/features/threads/sessionCheckouts.ts:76-78` |

<a id="interface-usePiRepositories"></a>

**`usePiRepositories`** · `src/frontend/features/threads/sessionCheckouts.ts:19-21` · function · ×14 files · ×16 uses

```ts
export function usePiRepositories(): PiRepository[]
```

The host's checkouts, empty until read.

<a id="interface-piSessionRepository"></a>

**`piSessionRepository`** · `src/frontend/features/threads/sessionCheckouts.ts:24-33` · function · ×11 files · ×13 uses

```ts
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in, itself or in one of its worktrees; the deepest one, so `~` never shadows `~/git/x`.

<a id="interface-piSessionFolder"></a>

**`piSessionFolder`** · `src/frontend/features/threads/sessionCheckouts.ts:58-61` · function · ×7 files · ×8 uses

```ts
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The folder a session is shown under: the main checkout for one in a worktree, else its cwd.

<a id="interface-usePiRepositoriesRead"></a>

**`usePiRepositoriesRead`** · `src/frontend/features/threads/sessionCheckouts.ts:13-16` · function · ×3 files · ×3 uses

```ts
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean }
```

The host's checkouts, empty until read; `isSettled` once a read answered or failed.

<a id="interface-piSessionPlace"></a>

**`piSessionPlace`** · `src/frontend/features/threads/sessionCheckouts.ts:64-69` · function · ×2 files · ×2 uses

```ts
export function piSessionPlace(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

Where a session ran, as a list names it: its checkout and named worktree, else its folder.

<a id="interface-isSessionInside"></a>

**`isSessionInside`** · `src/frontend/features/threads/sessionCheckouts.ts:72-74` · function · ×1 files · ×1 uses

```ts
export function isSessionInside(row: SessionRow, repository: PiRepository | undefined, directory: string): boolean
```

Whether the checkout of `row`, or its cwd without one, lies inside `directory`.

<a id="interface-piSessionCheckout"></a>

**`piSessionCheckout`** · `src/frontend/features/threads/sessionCheckouts.ts:50-55` · function · ×1 files · ×1 uses

```ts
export function piSessionCheckout(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The top folder of the checkout or worktree a session works in, its cwd outside of any.

<a id="interface-piSessionWorktree"></a>

**`piSessionWorktree`** · `src/frontend/features/threads/sessionCheckouts.ts:44-47` · function · ×1 files · ×1 uses

```ts
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null
```

The worktree a session ran in, null in the checkout itself and in a numbered worktree of the factory.

<a id="interface-piSessionsInside"></a>

**`piSessionsInside`** · `src/frontend/features/threads/sessionCheckouts.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[]
```
