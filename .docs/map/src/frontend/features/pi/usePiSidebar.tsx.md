# `src/frontend/features/pi/usePiSidebar.tsx`

The Pi sessions shown in the workspace sidebar: each repository's Sessions folder with its rows, pins and deletes.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/pi/sessionStore.ts`](sessionStore.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](../factory/FactorySurface.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](PiWorkspacePicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piSessionItem`](#interface-piSessionItem) | function | ×3 | ×3 | The workspace item opening `session` in a pi tab of checkout `repo`. | `src/frontend/features/pi/usePiSidebar.tsx:60-62` |
| [`PiSessionDot`](#interface-PiSessionDot) | function | ×2 | ×2 | The live dot of a session (`piStatusMark`). | `src/frontend/features/pi/usePiSidebar.tsx:177-180` |
| [`piSessionRepository`](#interface-piSessionRepository) | function | ×2 | ×5 | The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows… | `src/frontend/features/pi/usePiSidebar.tsx:43-51` |
| [`piSessionTitle`](#interface-piSessionTitle) | function | ×2 | ×3 | Sidebar, picker and tab title of a session: its name when it has one, else the first line of its first prompt. | `src/frontend/features/pi/usePiSidebar.tsx:19-21` |
| [`piSessionError`](#interface-piSessionError) | function | ×1 | ×1 | Readable text of a failed session action: a known pi-host error code as a short sentence, else `fallback`. | `src/frontend/features/pi/usePiSidebar.tsx:33-35` |
| [`piSessionWorktree`](#interface-piSessionWorktree) | function | ×1 | ×1 | Branch folder of a session that ran in a worktree, else null. | `src/frontend/features/pi/usePiSidebar.tsx:54-57` |
| [`piSessionsInside`](#interface-piSessionsInside) | function | ×1 | ×1 | Sessions belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it. | `src/frontend/features/pi/usePiSidebar.tsx:90-92` |
| [`piTokenText`](#interface-piTokenText) | function | ×1 | ×1 | Context size after a session's last answer as `84k`, `&lt;1k` below a thousand, nothing before the first answer. | `src/frontend/features/pi/usePiSidebar.tsx:171-174` |
| [`usePiSidebar`](#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for Pi coding sessions, from the app's session store. Workbench `document` chats stay with their file (G5). | `src/frontend/features/pi/usePiSidebar.tsx:209-295` |
| [`PiSessionNode`](#interface-PiSessionNode) | interface | ×0 | ×0 |  | `src/frontend/features/pi/usePiSidebar.tsx:64-67` |
| [`PiSessionsDot`](#interface-PiSessionsDot) | function | ×0 | ×0 | The most pressing dot of `sessionIds` (`piGroupMark`), e.g. on a Sessions section. | `src/frontend/features/pi/usePiSidebar.tsx:183-188` |
| [`PiStatusMark`](#interface-PiStatusMark) | interface | ×0 | ×0 | A session's dot: its tone, whether only its ring shows, and its accessible name. | `src/frontend/features/pi/usePiSidebar.tsx:114-118` |
| [`PiWorkspaceGroup`](#interface-PiWorkspaceGroup) | interface | ×0 | ×0 |  | `src/frontend/features/pi/usePiSidebar.tsx:94-98` |
| [`piGroupMark`](#interface-piGroupMark) | function | ×0 | ×0 | The most pressing mark of `statuses` at `now`, null when none has one. | `src/frontend/features/pi/usePiSidebar.tsx:141-144` |
| [`piSessionForest`](#interface-piSessionForest) | function | ×0 | ×0 | Forks nested under the session they branched from, a fork whose parent is not in `sessions` is a root. Newest first. | `src/frontend/features/pi/usePiSidebar.tsx:72-82` |
| [`piStatusMark`](#interface-piStatusMark) | function | ×0 | ×0 | The dot of a session's state at `now`, null while idle, read and cold. | `src/frontend/features/pi/usePiSidebar.tsx:128-135` |
| [`piUsageText`](#interface-piUsageText) | function | ×0 | ×0 | `30% · $0.45` once Pi reported them for an attached session. | `src/frontend/features/pi/usePiSidebar.tsx:163-168` |
| [`unmountedPiWorkspaces`](#interface-unmountedPiWorkspaces) | function | ×0 | ×0 | Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out. | `src/frontend/features/pi/usePiSidebar.tsx:101-111` |
| [`useNowUntil`](#interface-useNowUntil) | function | ×0 | ×0 | The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen. | `src/frontend/features/pi/usePiSidebar.tsx:147-156` |

<a id="interface-piSessionItem"></a>

**`piSessionItem`** · `src/frontend/features/pi/usePiSidebar.tsx:60-62` · function · ×3 files · ×3 uses

```tsx
export function piSessionItem(session: Pick<PiSessionInfo, "sessionId">, repo: string, projectSlug: string | null): WorkspaceItem
```

The workspace item opening `session` in a pi tab of checkout `repo`.

<a id="interface-PiSessionDot"></a>

**`PiSessionDot`** · `src/frontend/features/pi/usePiSidebar.tsx:177-180` · function · ×2 files · ×2 uses

```tsx
export function PiSessionDot({ sessionId }: { sessionId: string })
```

The live dot of a session (`piStatusMark`).

<a id="interface-piSessionRepository"></a>

**`piSessionRepository`** · `src/frontend/features/pi/usePiSidebar.tsx:43-51` · function · ×2 files · ×5 uses

```tsx
export function piSessionRepository(session: Pick<PiSessionInfo, "cwd">, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`).

<a id="interface-piSessionTitle"></a>

**`piSessionTitle`** · `src/frontend/features/pi/usePiSidebar.tsx:19-21` · function · ×2 files · ×3 uses

```tsx
export function piSessionTitle(session: Pick<PiSessionInfo, "name" | "firstMessage">): string
```

Sidebar, picker and tab title of a session: its name when it has one, else the first line of its first prompt.

<a id="interface-piSessionError"></a>

**`piSessionError`** · `src/frontend/features/pi/usePiSidebar.tsx:33-35` · function · ×1 files · ×1 uses

```tsx
export function piSessionError(cause: unknown, fallback: string): string
```

Readable text of a failed session action: a known pi-host error code as a short sentence, else `fallback`.

<a id="interface-piSessionWorktree"></a>

**`piSessionWorktree`** · `src/frontend/features/pi/usePiSidebar.tsx:54-57` · function · ×1 files · ×1 uses

```tsx
export function piSessionWorktree(session: Pick<PiSessionInfo, "cwd">, repository: PiRepository | undefined): string | null
```

Branch folder of a session that ran in a worktree, else null.

<a id="interface-piSessionsInside"></a>

**`piSessionsInside`** · `src/frontend/features/pi/usePiSidebar.tsx:90-92` · function · ×1 files · ×1 uses

```tsx
export function piSessionsInside(sessions: readonly PiSessionInfo[], directory: string, repositories: readonly PiRepository[]): PiSessionInfo[]
```

Sessions belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it.

<a id="interface-piTokenText"></a>

**`piTokenText`** · `src/frontend/features/pi/usePiSidebar.tsx:171-174` · function · ×1 files · ×1 uses

```tsx
export function piTokenText(tokens: number): string
```

Context size after a session's last answer as `84k`, `<1k` below a thousand, nothing before the first answer.

<a id="interface-usePiSidebar"></a>

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:209-295` · function · ×1 files · ×1 uses

```tsx
export function usePiSidebar({ onOpen, workspaceActions }: {
  onOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Extra icon actions on a directory row, keyed by its directory, `reportError` fills the section's error line. */
  workspaceActions?: (directory: string, label: string, reportError: (message: string) => void) => NonNullable<FileTreeItem["actions"]>
})
```

Sidebar rows for Pi coding sessions, from the app's session store. Workbench `document` chats stay with their file (G5).

- Each mount and each checkout outside the mounts gets a Sessions folder, worktree sessions sit under their main checkout
- Forks nest under their parent, a row shows its worktree, pin, context use, cost and running/waiting/unread dot
- A row opens its session, or switches to the tab already showing it; `+` starts a session in a new tab
- Sessions pin from their row's menu and delete with its trash button

<a id="interface-PiSessionNode"></a>

**`PiSessionNode`** · `src/frontend/features/pi/usePiSidebar.tsx:64-67` · interface · ×0 files · ×0 uses

```tsx
export interface PiSessionNode
```

<a id="interface-PiSessionsDot"></a>

**`PiSessionsDot`** · `src/frontend/features/pi/usePiSidebar.tsx:183-188` · function · ×0 files · ×0 uses

```tsx
export function PiSessionsDot({ sessionIds }: { sessionIds: readonly string[] })
```

The most pressing dot of `sessionIds` (`piGroupMark`), e.g. on a Sessions section.

<a id="interface-PiStatusMark"></a>

**`PiStatusMark`** · `src/frontend/features/pi/usePiSidebar.tsx:114-118` · interface · ×0 files · ×0 uses

```tsx
export interface PiStatusMark
```

A session's dot: its tone, whether only its ring shows, and its accessible name.

<a id="interface-PiWorkspaceGroup"></a>

**`PiWorkspaceGroup`** · `src/frontend/features/pi/usePiSidebar.tsx:94-98` · interface · ×0 files · ×0 uses

```tsx
export interface PiWorkspaceGroup
```

<a id="interface-piGroupMark"></a>

**`piGroupMark`** · `src/frontend/features/pi/usePiSidebar.tsx:141-144` · function · ×0 files · ×0 uses

```tsx
export function piGroupMark(statuses: readonly MarkedStatus[], now = Date.now()): PiStatusMark | null
```

The most pressing mark of `statuses` at `now`, null when none has one.

<a id="interface-piSessionForest"></a>

**`piSessionForest`** · `src/frontend/features/pi/usePiSidebar.tsx:72-82` · function · ×0 files · ×0 uses

```tsx
export function piSessionForest(sessions: readonly PiSessionInfo[]): PiSessionNode[]
```

Forks nested under the session they branched from, a fork whose parent is not in `sessions` is a root. Newest first.

<a id="interface-piStatusMark"></a>

**`piStatusMark`** · `src/frontend/features/pi/usePiSidebar.tsx:128-135` · function · ×0 files · ×0 uses

```tsx
export function piStatusMark(status: MarkedStatus, now = Date.now()): PiStatusMark | null
```

The dot of a session's state at `now`, null while idle, read and cold.

- Waiting, running (pulsing) and failed win
- Otherwise filled means unread, hollow read; green means ready: the prompt cache is warm, so going on is cheap

<a id="interface-piUsageText"></a>

**`piUsageText`** · `src/frontend/features/pi/usePiSidebar.tsx:163-168` · function · ×0 files · ×0 uses

```tsx
export function piUsageText(status: { contextPercent?: number; cost?: number }): string
```

`30% · $0.45` once Pi reported them for an attached session.

<a id="interface-unmountedPiWorkspaces"></a>

**`unmountedPiWorkspaces`** · `src/frontend/features/pi/usePiSidebar.tsx:101-111` · function · ×0 files · ×0 uses

```tsx
export function unmountedPiWorkspaces(sessions: readonly PiSessionInfo[], repositoryOf: (session: PiSessionInfo) => PiRepository | undefined, mounts: readonly string[]): PiWorkspaceGroup[]
```

Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out.

<a id="interface-useNowUntil"></a>

**`useNowUntil`** · `src/frontend/features/pi/usePiSidebar.tsx:147-156` · function · ×0 files · ×0 uses

```tsx
export function useNowUntil(untils: readonly (number | undefined)[]): number
```

The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen.
