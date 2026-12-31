// The agent sessions of the workspace sidebar, a Sessions folder per directory, the session status dots, and what deleting a
// session on the desktop does.
"use client"

import { useLayoutEffect, useMemo, useRef, useState } from "react"
import { Bot, Pin, PinOff } from "lucide-react"
import type { FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { StatusDot } from "@/components/ui/StatusDot"
import { newPiItem, piThreadOf, threadItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { forgetComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { piDraftKey } from "./composerInput"
import { useUnmergedConfirmation } from "./useUnmergedConfirmation"
import { overallShare, type GateProgress } from "@/features/threads/WorkspaceProgress"
import { useNowMs } from "@/hooks/useNowMs"
import { isSessionInside, piSessionFolder, piSessionRepository, piSessionWorktree, usePiRepositories } from "@/features/threads/sessionCheckouts"
import {
  sessionGroupMark, sessionStatusMark, useNowUntil, useSessionRows, useSessionStatuses, useThreadSessionStatus, type SessionStatusMark,
} from "@/features/threads/threadSessions"
import {
  deleteSessionRow, pinSessionRow, sessionForest, type PiRepository, type SessionNode, type SessionRow, type SessionStatus,
} from "@/lib/client"
import { pressSessionInFront } from "./factory/snapFactoryView"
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
  return mark ? <StatusDot label={isSupervisor ? `Supervisor, ${mark.label}` : mark.label} tone={mark.tone} hollow={mark.hollow} large={isSupervisor} share={share} /> : null
}

/** Turns cold on screen when the session's cache does; `progress` of its merge shows as an arc around it. */
export function PiStatusDot({ status, isSupervisor, progress = null }: { status: SessionStatus; isSupervisor?: boolean; progress?: GateProgress | null }) {
  const now = useNowMs(PROGRESS_CLOCK_MS, progress !== null)
  return <MarkDot isSupervisor={isSupervisor} share={progress ? overallShare(progress, now) : 0} mark={sessionStatusMark(status, useNowUntil([status.cachedUntil]))} />
}

export function usePiThreadUnread(threadId: string | null): boolean {
  return useThreadSessionStatus(threadId).unread
}

/** The most pressing dot of `statuses`. */
export function PiSessionsDot({ statuses }: { statuses: readonly SessionStatus[] }) {
  return <MarkDot mark={sessionGroupMark(statuses, useNowUntil(statuses.map((status) => status.cachedUntil)))} />
}

/** Deletes a session and its composer draft; the front tab falls back to the start page if it shows the session by then. */
export function useSessionDelete(): (row: SessionRow) => Promise<void> {
  const front = useTab()
  // The user may have opened another session in the tab while the delete ran
  const currentFront = useRef(front)
  useLayoutEffect(() => { currentFront.current = front }, [front])
  return async (row) => {
    await deleteSessionRow(row)
    // Else the draft stays in `localStorage` for good
    forgetComposerDraft(piDraftKey(row.key))
    const { tab, dropItem } = currentFront.current
    if (piThreadOf(tab) === row.key) dropItem()
  }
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
 * The caller renders `dialog`, which asks before unmerged work is deleted.
 */
export function usePiSidebar({ onOpen, workspaceActions }: {
  onOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Extra icon actions on a directory row, keyed by its directory, `reportError` fills the section's error line. */
  workspaceActions?: (directory: string, label: string, reportError: (message: string) => void) => NonNullable<FileTreeItem["actions"]>
}) {
  const { tab } = useTab()
  const { rows: listed } = useSessionRows()
  const repositories = usePiRepositories()
  // Hidden before the list reads again
  const [deleted, setDeleted] = useState<ReadonlySet<string>>(() => new Set())
  const [error, setError] = useState("")
  const { confirmRemoval, dialog } = useUnmergedConfirmation()
  const deleteSession = useSessionDelete()
  const shownThreadId = piThreadOf(tab)
  const rows = listed.filter((row) => !row.thread.archived && !deleted.has(row.key))
  const statuses = useSessionStatuses(listed)
  const checkouts = useMemo(() => new Map(listed.map((row) => [row.key, piSessionRepository(row, repositories)])), [listed, repositories])
  const repositoryOf = (row: SessionRow) => checkouts.get(row.key)

  const remove = async (row: SessionRow) => {
    const showAgain = () => setDeleted((current) => new Set([...current].filter((key) => key !== row.key)))
    setError("")
    setDeleted((current) => new Set(current).add(row.key))
    try {
      if (!await confirmRemoval(row.key, row.title, "delete")) return showAgain()
      await deleteSession(row)
    } catch (cause) {
      showAgain()
      setError(errorMessage(cause, "Could not delete this session"))
    }
  }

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
    if (row.key === shownThreadId) return pressSessionInFront(row.key, piSessionFolder(row, repositories))
    onOpen?.(threadItem(row.thread, projectSlug))
  }

  const sessionItem = (node: SessionNode, projectSlug: string | null): FileTreeItem<string> => {
    const { row } = node
    const { pinned } = row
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

  const directoryCode = (directory: string, name: string, projectSlug: string | null, directoryRows: readonly SessionRow[] = rows.filter((row) => isSessionInside(row, repositoryOf(row), directory))): FileTreeItem<string> => ({
    id: `${directory}/:code`,
    label: "Sessions",
    icon: Bot,
    signal: <PiSessionsDot statuses={directoryRows.map((row) => statuses.get(row.key)!)} />,
    type: "folder",
    create: { label: `New session in ${name}`, onClick: () => onOpen?.(newPiItem(directory, projectSlug), true) },
    childLimit: SESSION_LIMIT,
    children: sessionForest(directoryRows).map((node) => sessionItem(node, projectSlug)),
  })

  const directoryActions = (directory: string, name: string) => workspaceActions?.(directory, name, setError) ?? []

  const unmountedWorkspaces = (mounts: readonly string[]) => unmountedPiWorkspaces(rows, repositoryOf, mounts)

  return { error, dialog, directoryCode, directoryActions, unmountedWorkspaces }
}
