// The agent sessions of the workspace sidebar, a Sessions folder per directory, the session status dots, and what archiving or
// deleting a session in a desktop list does.
"use client"

import { useCallback, useLayoutEffect, useMemo, useRef, useState } from "react"
import { Bot, Pin, PinOff } from "lucide-react"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { newPiItem, piThreadOf, threadItem, useTab, type TabContextValue, type WorkspaceItem } from "@/contexts/TabContext"
import { forgetComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { piDraftKey } from "./composerInput"
import { useUnmergedConfirmation } from "./useUnmergedConfirmation"
import { SessionDot } from "@/components/ui/SessionDot"
import { useFollowedStandings } from "@/features/threads/sessionStandings"
import { overallShare, type GateProgress } from "@/features/threads/WorkspaceProgress"
import { useNowMs } from "@/hooks/useNowMs"
import { isSessionInside, piSessionFolder, piSessionRepository, piSessionWorktree, usePiRepositories } from "@/features/threads/sessionCheckouts"
import {
  sessionGroupMark, sessionStatusMark, useNowUntil, useSessionRows, type SessionStatusMark,
} from "@/features/threads/threadSessions"
import {
  archiveSessionRow, deleteSessionRow, pinSessionRow, sessionForest, type PiRepository, type SessionNode, type SessionRow, type SessionStatus,
} from "@/lib/client"
import { pressSessionInFront } from "./factory/snapFactoryView"
import { sessionRowId } from "@/lib/domain/threads"
import { PATH_COLLATOR, isInside, trimSlash } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"

const PROGRESS_CLOCK_MS = 1_000
const SESSION_LIMIT = 5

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

function MarkDot({ mark, isSupervisor = false, share }: { mark: SessionStatusMark | null; isSupervisor?: boolean; share?: number }) {
  return mark ? <SessionDot state={mark.state} label={isSupervisor ? `Supervisor, ${mark.label}` : mark.label} share={share} /> : null
}

/** Turns cold on screen when the session's cache does; `progress` of its merge shows as an arc around it. */
export function PiStatusDot({ status, isSupervisor, progress = null }: { status: SessionStatus; isSupervisor?: boolean; progress?: GateProgress | null }) {
  const now = useNowMs(PROGRESS_CLOCK_MS, progress !== null)
  return <MarkDot isSupervisor={isSupervisor} share={progress ? overallShare(progress, now) : 0} mark={sessionStatusMark(status, useNowUntil([status.cachedUntil]))} />
}

/** The most pressing dot of `statuses`. */
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] }) {
  return <MarkDot mark={sessionGroupMark(statuses)} />
}

/** The tab in front at the time of the call. */
export type ReadFront = () => Pick<TabContextValue, "tab" | "dropItem">

/** A stable function: those who only get it do not render on a tab switch. */
export function useReadFront(): ReadFront {
  const front = useTab()
  const currentFront = useRef(front)
  useLayoutEffect(() => { currentFront.current = front }, [front])
  return useCallback(() => currentFront.current, [])
}

/** Deletes a session and its composer draft. */
async function deleteSession(row: SessionRow): Promise<void> {
  await deleteSessionRow(row)
  // Else the draft stays in `localStorage` for good
  forgetComposerDraft(piDraftKey(row.key))
}

interface RemovalOptions {
  /** Hide the row before the check for unmerged work, not only once the removal is confirmed. */
  hidesAtOnce?: boolean
  onConfirmed?: () => void
}

/**
 * Archives, deletes and restores the sessions of one list, hiding each row while its change runs.
 * The caller leaves out the `hidden` rows, shows `error` and renders `dialog`, which asks before unmerged work goes.
 */
export function useSessionRemoval(readFront: ReadFront) {
  const [hidden, setHidden] = useState<ReadonlySet<string>>(() => new Set())
  const [error, setError] = useState("")
  const { confirmRemoval, dialog } = useUnmergedConfirmation()
  // Includes the check for unmerged work: a second press starts no second removal
  const removing = useRef(new Set<string>())
  const hide = ({ key }: SessionRow) => setHidden((current) => new Set(current).add(key))
  const showAgain = ({ key }: SessionRow) => setHidden((current) => new Set([...current].filter((other) => other !== key)))

  /** The front tab falls back to the start page if it shows the session once it is removed. */
  const remove = async (row: SessionRow, action: "archive" | "delete", { hidesAtOnce = false, onConfirmed }: RemovalOptions = {}) => {
    if (removing.current.has(row.key)) return
    removing.current.add(row.key)
    setError("")
    if (hidesAtOnce) hide(row)
    try {
      if (!await confirmRemoval(row.key, row.title, action)) return
      onConfirmed?.()
      hide(row)
      await (action === "delete" ? deleteSession(row) : archiveSessionRow(row, true))
      // The user may have opened another session in the tab meanwhile
      const { tab, dropItem } = readFront()
      if (piThreadOf(tab) === row.key) dropItem()
    } catch (cause) {
      setError(errorMessage(cause, `Could not ${action} this session`))
    } finally {
      removing.current.delete(row.key)
      showAgain(row)
    }
  }

  /** Rejects when it fails. */
  const restore = async (row: SessionRow) => {
    hide(row)
    try {
      await archiveSessionRow(row, false)
    } finally {
      showAgain(row)
    }
  }

  return { hidden, error, setError, remove, restore, dialog }
}

function SessionMeta({ worktree, pinned, status, isSupervisor }: { worktree: string | null; pinned: boolean; status: SessionStatus; isSupervisor: boolean | undefined }) {
  return <span className="flex items-center gap-1.5 text-ink-faint">
    {worktree && <span className="max-w-20 truncate">{worktree}</span>}
    {pinned && <Pin role="img" aria-label="Pinned" className="h-3 w-3" />}
    <PiStatusDot status={status} isSupervisor={isSupervisor} />
  </span>
}

/**
 * Sidebar rows for agent sessions: worktree sessions under their main checkout, forks under their parent.
 * The caller renders `dialog`, which asks before unmerged work is deleted, and marks the row of the session in front.
 */
export function usePiSidebar({ readFront, onOpen, workspaceActions }: {
  readFront: ReadFront
  onOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Extra icon actions on a directory row, keyed by its directory, `reportError` fills the section's error line. */
  workspaceActions?: (directory: string, label: string, reportError: (message: string) => void) => NonNullable<FileTreeItem["actions"]>
}) {
  const { rows: listed } = useSessionRows()
  const repositories = usePiRepositories()
  const { hidden, error, setError, remove, dialog } = useSessionRemoval(readFront)
  const rows = listed.filter((row) => !row.thread.archived && !hidden.has(row.key))
  const { statusOf } = useFollowedStandings(listed)
  const checkouts = useMemo(() => new Map(listed.map((row) => [row.key, piSessionRepository(row, repositories)])), [listed, repositories])
  const repositoryOf = (row: SessionRow) => checkouts.get(row.key)

  const pin = async (row: SessionRow, pinned: boolean) => {
    setError("")
    try {
      await pinSessionRow(row, pinned)
    } catch (cause) {
      setError(errorMessage(cause, "Could not pin this session"))
    }
  }

  const open = (row: SessionRow, projectSlug: string | null) => {
    setError("")
    if (row.key === piThreadOf(readFront().tab)) return pressSessionInFront(piSessionFolder(row, repositories))
    onOpen?.(threadItem(row.thread, projectSlug))
  }

  const sessionItem = (node: SessionNode, projectSlug: string | null): FileTreeItem<string> => {
    const { row } = node
    const status = statusOf(row)
    const { pinned } = row
    return {
      id: sessionRowId(row.key),
      label: row.title,
      isUnread: status.unread,
      type: node.forks.length > 0 ? "folder" : "element",
      meta: <SessionMeta worktree={piSessionWorktree(row, repositoryOf(row))} pinned={pinned} status={status} isSupervisor={row.thread.isSupervisor} />,
      onSelect: () => open(row, projectSlug),
      actions: [
        { label: `${pinned ? "Unpin" : "Pin"} ${row.title}`, menuLabel: pinned ? "Unpin" : "Pin", icon: pinned ? PinOff : Pin, onClick: () => { void pin(row, !pinned) } },
      ],
      onDelete: () => { void remove(row, "delete", { hidesAtOnce: true }) },
      children: node.forks.map((fork) => sessionItem(fork, projectSlug)),
    }
  }

  const directoryCode = (directory: string, name: string, projectSlug: string | null, directoryRows: readonly SessionRow[] = rows.filter((row) => isSessionInside(row, repositoryOf(row), directory))): FileTreeItem<string> => ({
    id: `${directory}/:code`,
    label: "Sessions",
    icon: Bot,
    signal: <PiSessionsDot statuses={directoryRows.map(statusOf)} />,
    type: "folder",
    create: { label: `New session in ${name}`, onClick: () => onOpen?.(newPiItem(directory, projectSlug), true) },
    childLimit: SESSION_LIMIT,
    children: sessionForest(directoryRows).map((node) => sessionItem(node, projectSlug)),
  })

  const directoryActions = (directory: string, name: string) => workspaceActions?.(directory, name, setError) ?? []

  const unmountedWorkspaces = (mounts: readonly string[]) => unmountedPiWorkspaces(rows, repositoryOf, mounts)

  return { error, dialog, directoryCode, directoryActions, unmountedWorkspaces }
}
