// The Pi sessions shown in the workspace sidebar: each repository's Sessions folder with its rows, pins and deletes, plus the
// checkout lookup, status dots and repository list the session picker, workspace picker and tab picker share.
// - Rows are threads (`features/threads/threadSessions`), without the archived ones
// - Deleting a thread also forgets its composer draft and chips, so they do not stay in `localStorage`
"use client"

import { useMemo, useState } from "react"
import { Bot, Pin, PinOff } from "lucide-react"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { StatusDot } from "@/components/ui/StatusDot"
import { itemOf, newPiItem, threadItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { forgetComposerDraft, piDraftKey } from "@/features/chat/composer/useComposerDraft"
import {
  sessionGroupMark, sessionStatusMark, useNowUntil, useSessionRows, useSessionStatuses, useThreadSessionStatus, type SessionStatusMark,
} from "@/features/threads/threadSessions"
import { useResourceOnMount } from "@/hooks/useResource"
import {
  createResource, deleteSessionRow, fetchPiRepositories, pinSessionRow, sessionForest,
  type PiRepository, type SessionNode, type SessionRow, type SessionStatus,
} from "@/lib/client"
import { PATH_COLLATOR, baseName, dirName, isInside, relativeIn, trimSlash } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"

/** Session rows a Sessions folder shows before "Show more". */
const SESSION_LIMIT = 5
const NO_REPOSITORIES: PiRepository[] = []

const repositoriesResource = createResource<PiRepository[]>(() => fetchPiRepositories())

/** The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed. */
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean } {
  const { value, error } = useResourceOnMount(repositoriesResource)
  return { repositories: value ?? NO_REPOSITORIES, isSettled: value !== undefined || error !== null }
}

/** The checkouts under `~/git`, empty until read. */
export function usePiRepositories(): PiRepository[] {
  return usePiRepositoriesRead().repositories
}

/** Where the backend puts the worktrees of the checkout at `repositoryPath`: `<git home>/worktrees/<repo>/<branch>`. */
function worktreeHome(repositoryPath: string): string {
  return `${dirName(trimSlash(repositoryPath))}/worktrees/${baseName(trimSlash(repositoryPath))}`
}

/** The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`). */
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined {
  let best: PiRepository | undefined
  let depth = -1
  for (const repository of repositories) {
    const home = isInside(session.cwd, repository.path) ? repository.path : isInside(session.cwd, worktreeHome(repository.path)) ? worktreeHome(repository.path) : null
    if (home !== null && trimSlash(home).length > depth) [best, depth] = [repository, trimSlash(home).length]
  }
  return best
}

/** The factory's numbered worktrees (pi-slots, reading folders), which sessions take in turns: their name says nothing about a session. */
const FACTORY_FOLDER_NAME = /^(slot|read)-\d+$/

function worktreeName(cwd: string, repository: PiRepository | undefined): string | null {
  if (!repository || !isInside(cwd, worktreeHome(repository.path))) return null
  return relativeIn(worktreeHome(repository.path), cwd).split("/")[0] || null
}

/** Branch folder of a session that ran in a worktree of its own name, else null. */
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null {
  const name = worktreeName(session.cwd, repository)
  return name === null || FACTORY_FOLDER_NAME.test(name) ? null : name
}

/** The folder a session is shown under: the main checkout for one in a worktree, else its cwd. */
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string {
  const repository = piSessionRepository(session, repositories)
  return repository && worktreeName(session.cwd, repository) !== null ? repository.path : session.cwd
}

/** Whether `row`, resolved to its checkout `repository`, belongs to `directory`: its checkout (else its cwd) lies inside it. */
function belongsTo(row: SessionRow, repository: PiRepository | undefined, directory: string): boolean {
  return isInside(trimSlash(repository?.path ?? row.cwd), directory)
}

/** Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it. */
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[] {
  return rows.filter((row) => belongsTo(row, piSessionRepository(row, repositories), directory))
}

export interface PiWorkspaceGroup {
  path: string
  label: string
  sessions: SessionRow[]
}

/** Checkouts holding sessions outside every mount, by name. Sessions outside every checkout cannot reopen and are left out. */
export function unmountedPiWorkspaces(rows: readonly SessionRow[], repositoryOf: (row: SessionRow) => PiRepository | undefined, mounts: readonly string[]): PiWorkspaceGroup[] {
  const groups = new Map<string, PiWorkspaceGroup>()
  for (const row of rows) {
    const repository = repositoryOf(row)
    if (!repository || mounts.some((mount) => isInside(repository.path, mount))) continue
    const group = groups.get(repository.path) ?? { path: trimSlash(repository.path), label: repository.name, sessions: [] }
    group.sessions.push(row)
    groups.set(repository.path, group)
  }
  return [...groups.values()].sort((left, right) => PATH_COLLATOR.compare(left.label, right.label))
}

function MarkDot({ mark, isSupervisor = false }: { mark: SessionStatusMark | null; isSupervisor?: boolean }) {
  return mark ? <span role="img" aria-label={isSupervisor ? `Supervisor, ${mark.label}` : mark.label} className="flex items-center"><StatusDot tone={mark.tone} hollow={mark.hollow} large={isSupervisor} /></span> : null
}

/** The dot of `status` (`sessionStatusMark`), turning cold on screen when its cache does; larger for a session that started a factory wave. */
export function PiStatusDot({ status, isSupervisor }: { status: SessionStatus; isSupervisor?: boolean }) {
  return <MarkDot isSupervisor={isSupervisor} mark={sessionStatusMark(status, useNowUntil([status.cachedUntil]))} />
}

/** Whether thread `threadId` changed since the user last read it; false for null. */
export function usePiThreadUnread(threadId: string | null): boolean {
  return useThreadSessionStatus(threadId).unread
}

/** The most pressing dot of `statuses` (`sessionGroupMark`), e.g. on a Sessions section. */
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] }) {
  return <MarkDot mark={sessionGroupMark(statuses, useNowUntil(statuses.map((status) => status.cachedUntil)))} />
}

/** Row end of a session: worktree branch, pin, state dot. */
function SessionMeta({ worktree, pinned, status, isSupervisor }: { worktree: string | null; pinned: boolean; status: SessionStatus; isSupervisor: boolean | undefined }) {
  return <span className="flex items-center gap-1.5 text-ink-faint">
    {worktree && <span className="max-w-20 truncate">{worktree}</span>}
    {pinned && <Pin role="img" aria-label="Pinned" className="h-3 w-3" />}
    <PiStatusDot status={status} isSupervisor={isSupervisor} />
  </span>
}

/**
 * Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5).
 *
 * - Each mount and each checkout outside the mounts gets a Sessions folder, worktree sessions sit under their main checkout
 * - Forks nest under their parent, a row shows its worktree, pin and running/waiting/unread dot
 * - A row opens its thread (a file's row imports it first), or switches to the tab already showing it; `+` starts a thread in a new tab
 * - Sessions pin from their row's menu and delete with its trash button
 */
export function usePiSidebar({ onOpen, workspaceActions }: {
  onOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Extra icon actions on a directory row, keyed by its directory, `reportError` fills the section's error line. */
  workspaceActions?: (directory: string, label: string, reportError: (message: string) => void) => NonNullable<FileTreeItem["actions"]>
}) {
  const { tab } = useTab()
  const { rows: listed } = useSessionRows()
  const repositories = usePiRepositories()
  /** Rows deleted before the list reads again. */
  const [deleted, setDeleted] = useState<ReadonlySet<string>>(() => new Set())
  const [pins, setPins] = useState<ReadonlyMap<string, boolean>>(() => new Map())
  const [error, setError] = useState("")
  const shownThreadId = itemOf(tab, "pi")?.pi?.threadId ?? null
  const rows = listed.filter((row) => !row.thread.archived && !deleted.has(row.key))
  const statuses = useSessionStatuses(listed)
  /** Each row's checkout, resolved once per list. */
  const checkouts = useMemo(() => new Map(listed.map((row) => [row.key, piSessionRepository(row, repositories)])), [listed, repositories])
  const repositoryOf = (row: SessionRow) => checkouts.get(row.key)

  /** Hide the row at once, bring it back when the delete fails. */
  const remove = async (row: SessionRow) => {
    setError("")
    setDeleted((current) => new Set(current).add(row.key))
    try {
      const thread = await deleteSessionRow(row)
      forgetComposerDraft(piDraftKey(thread.threadId))
    } catch (cause) {
      setDeleted((current) => new Set([...current].filter((key) => key !== row.key)))
      setError(errorMessage(cause, "Could not delete this session"))
    }
  }

  const pin = async (row: SessionRow, pinned: boolean) => {
    setError("")
    setPins((current) => new Map(current).set(row.key, pinned))
    try {
      await pinSessionRow(row, pinned)
    } catch (cause) {
      setPins((current) => new Map([...current].filter(([key]) => key !== row.key)))
      setError(errorMessage(cause, "Could not pin this session"))
    }
  }

  const open = (row: SessionRow, projectSlug: string | null) => {
    setError("")
    onOpen?.(threadItem(row.thread, projectSlug))
  }

  const sessionItem = (node: SessionNode, projectSlug: string | null): FileTreeItem<string> => {
    const { row } = node
    const pinned = pins.get(row.key) ?? row.pinned
    return {
      id: `pi:${row.key}`,
      label: row.title,
      type: node.forks.length > 0 ? "folder" : "element",
      isActive: row.key === shownThreadId,
      meta: <SessionMeta worktree={piSessionWorktree(row, repositoryOf(row))} pinned={pinned} status={statuses.get(row.key)!} isSupervisor={row.thread.isSupervisor} />,
      onSelect: () => open(row, projectSlug),
      actions: [
        { label: `${pinned ? "Unpin" : "Pin"} ${row.title}`, menuLabel: pinned ? "Unpin" : "Pin", icon: pinned ? PinOff : Pin, onClick: () => { void pin(row, !pinned) } },
      ],
      onDelete: () => { void remove(row) },
      children: node.forks.map((fork) => sessionItem(fork, projectSlug)),
    }
  }

  /** The "Sessions" folder of a directory row, from `directoryRows` or every row belonging to `directory`. */
  const directoryCode = (directory: string, name: string, projectSlug: string | null, directoryRows: readonly SessionRow[] = rows.filter((row) => belongsTo(row, repositoryOf(row), directory))): FileTreeItem<string> => ({
    id: `${directory}/:code`,
    label: "Sessions",
    icon: Bot,
    signal: <PiSessionsDot statuses={directoryRows.map((row) => statuses.get(row.key)!)} />,
    type: "folder",
    create: { label: `New session in ${name}`, onClick: () => onOpen?.(newPiItem(directory, projectSlug), true) },
    childLimit: SESSION_LIMIT,
    children: sessionForest(directoryRows).map((node) => sessionItem(node, projectSlug)),
  })

  /** Extra icon actions of a directory row. */
  const directoryActions = (directory: string, name: string) => workspaceActions?.(directory, name, setError) ?? []

  /** Every checkout outside all `mounts` holding sessions, with them. */
  const unmountedWorkspaces = (mounts: readonly string[]) => unmountedPiWorkspaces(rows, repositoryOf, mounts)

  return { error, directoryCode, directoryActions, unmountedWorkspaces }
}
