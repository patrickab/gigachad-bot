// The Pi sessions shown in the workspace sidebar: each repository's Sessions folder with its rows, pins and deletes, plus the
// checkout lookup, status dots and repository list the session picker, workspace picker and tab picker share.
// - Rows are threads and not-yet-imported interactive session files (`features/threads/threadSessions`); opening, pinning or
//   deleting a file's row imports it first
// - Deleting a thread also forgets its composer draft and chips, so they do not stay in `localStorage`
"use client"

import { useEffect, useMemo, useState } from "react"
import { Bot, Pin, PinOff } from "lucide-react"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { itemOf, newPiItem, threadItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { forgetComposerDraft, piDraftKey } from "@/features/chat/composer/useComposerDraft"
import {
  deleteSessionRow, pinSessionRow, sessionForest, threadOfRow, useSessionRows, useSessionStatuses, useThreadSessionStatus,
  type SessionNode, type SessionRow, type SessionStatus,
} from "@/features/threads/threadSessions"
import { useResource } from "@/features/threads/useResource"
import { fetchPiRepositories, type PiRepository } from "@/lib/backend/api"
import { PATH_COLLATOR, baseName, dirName, isInside, relativeIn, trimSlash } from "@/lib/paths"
import { createResource } from "@/lib/resource"
import { errorMessage } from "@/lib/utils"

/** Session rows a Sessions folder shows before "Show more". */
const SESSION_LIMIT = 5
const NO_REPOSITORIES: PiRepository[] = []

const repositoriesResource = createResource<PiRepository[]>(() => fetchPiRepositories())

/** The checkouts under `~/git` (`/api/pi/repos`), empty until read. */
export function usePiRepositories(): PiRepository[] {
  return useResource(repositoriesResource).value ?? NO_REPOSITORIES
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

/** Branch folder of a session that ran in a worktree, else null. */
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null {
  if (!repository || !isInside(session.cwd, worktreeHome(repository.path))) return null
  return relativeIn(worktreeHome(repository.path), session.cwd).split("/")[0] || null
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

/** A session's dot: its tone, whether only its ring shows, and its accessible name. */
export interface PiStatusMark {
  tone: StatusTone
  hollow: boolean
  label: string
}

type MarkedStatus = Pick<SessionStatus, "running" | "waiting" | "unread"> & Partial<Pick<SessionStatus, "failed" | "cachedUntil">>

/**
 * The dot of a session's state at `now`, null while idle, read and cold.
 *
 * - Waiting, running (pulsing) and failed win
 * - Otherwise filled means unread, hollow read; green means ready: the prompt cache is warm, so going on is cheap
 */
export function piStatusMark(status: MarkedStatus, now = Date.now()): PiStatusMark | null {
  if (status.waiting) return { tone: "attention", hollow: false, label: "Waiting" }
  if (status.running) return { tone: "active", hollow: false, label: "Running" }
  if (status.failed) return { tone: "error", hollow: false, label: "Failed" }
  const ready = status.cachedUntil !== undefined && status.cachedUntil > now
  if (status.unread) return ready ? { tone: "done", hollow: false, label: "Unread, ready" } : { tone: "ready", hollow: false, label: "Unread" }
  return ready ? { tone: "done", hollow: true, label: "Ready" } : null
}

/** Rank of a mark for the one a group of sessions shows: what needs the user first. */
const MARK_RANK = ["Waiting", "Running", "Failed", "Unread, ready", "Unread", "Ready"]

/** The most pressing mark of `statuses` at `now`, null when none has one. */
export function piGroupMark(statuses: readonly MarkedStatus[], now = Date.now()): PiStatusMark | null {
  const marks = statuses.map((status) => piStatusMark(status, now)).filter((mark) => mark !== null)
  return marks.sort((left, right) => MARK_RANK.indexOf(left.label) - MARK_RANK.indexOf(right.label))[0] ?? null
}

/** The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen. */
export function useNowUntil(untils: readonly (number | undefined)[]): number {
  const [now, setNow] = useState(Date.now)
  const next = Math.min(...untils.filter((until): until is number => until !== undefined && until > now))
  useEffect(() => {
    if (!Number.isFinite(next)) return
    const timer = window.setTimeout(() => setNow(Date.now()), Math.min(next - Date.now() + 50, 2 ** 31 - 1))
    return () => window.clearTimeout(timer)
  }, [next])
  return now
}

function MarkDot({ mark }: { mark: PiStatusMark | null }) {
  return mark ? <span role="img" aria-label={mark.label} className="flex items-center"><StatusDot tone={mark.tone} hollow={mark.hollow} /></span> : null
}

/** The dot of `status` (`piStatusMark`), turning cold on screen when its cache does. */
export function PiStatusDot({ status }: { status: SessionStatus }) {
  return <MarkDot mark={piStatusMark(status, useNowUntil([status.cachedUntil]))} />
}

/** The live dot of thread `threadId` (`piStatusMark`). */
export function PiSessionDot({ threadId }: { threadId: string }) {
  return <PiStatusDot status={useThreadSessionStatus(threadId)} />
}

/** Whether thread `threadId` changed since the user last read it; false for null. */
export function usePiThreadUnread(threadId: string | null): boolean {
  return useThreadSessionStatus(threadId).unread
}

/** The most pressing dot of `statuses` (`piGroupMark`), e.g. on a Sessions section. */
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] }) {
  return <MarkDot mark={piGroupMark(statuses, useNowUntil(statuses.map((status) => status.cachedUntil)))} />
}

/** Row end of a session: worktree branch, pin, state dot. */
function SessionMeta({ worktree, pinned, status }: { worktree: string | null; pinned: boolean; status: SessionStatus }) {
  return <span className="flex items-center gap-1.5 text-ink-faint">
    {worktree && <span className="max-w-20 truncate">{worktree}</span>}
    {pinned && <Pin role="img" aria-label="Pinned" className="h-3 w-3" />}
    <PiStatusDot status={status} />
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
  const rows = listed.filter((row) => !deleted.has(row.key))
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

  const open = async (row: SessionRow, projectSlug: string | null) => {
    setError("")
    try {
      onOpen?.(threadItem(await threadOfRow(row), projectSlug))
    } catch (cause) {
      setError(errorMessage(cause, "Could not open this session"))
    }
  }

  const sessionItem = (node: SessionNode, projectSlug: string | null): FileTreeItem<string> => {
    const { row } = node
    const pinned = pins.get(row.key) ?? row.pinned
    return {
      id: `pi:${row.key}`,
      label: row.title,
      type: node.forks.length > 0 ? "folder" : "element",
      isActive: row.key === shownThreadId,
      meta: <SessionMeta worktree={piSessionWorktree(row, repositoryOf(row))} pinned={pinned} status={statuses.get(row.key)!} />,
      onSelect: () => { void open(row, projectSlug) },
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
