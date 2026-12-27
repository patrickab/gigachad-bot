// The sidebar's inbox: the sessions of the last hour, pinned ones and older ones waiting, unread, under way or with unmerged work, grouped by what they need, each with a rename and an archive button.
// - Unmerged work keeps its session listed until it is merged or the session archived: its worktree is released when idle, and nothing else would tell of its branch
// - Watches the workspace of every session it lists, to show its review or merge: one shared poll per thread, only while the sidebar is open
import { useState } from "react"
import { Archive, GitBranch, Pencil, Pin } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineText } from "@/components/ui/InlineText"
import { SessionCard } from "@/components/ui/SessionCard"
import { piThreadOf, threadItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { heldSupervisedWork, useSupervisedWork } from "@/features/threads/useSupervisedWork"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import { useUnmergedConfirmation } from "./useUnmergedConfirmation"
import { useUnmergedThreads, useHeldWorkspaces, useWatchedThreadWorkspace, workspaceJob } from "@/features/threads/threadWorkspace"
import { LoadingCircle, TimeLeft, timeLeftMs } from "@/features/threads/WorkspaceProgress"
import { mergeFailure } from "@/features/threads/mergeSteps"
import { useNowMs } from "@/hooks/useNowMs"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { archiveSessionRow, currentReadMarks, IDLE_SESSION_STATUS, renameSessionRow, sessionRowList, sessionStatus, subagentThreadsResource, threadWorkspaceResource, unmergedThreadsResource, type SessionRow, type SessionStatus } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { shortPath } from "@/lib/paths"
import { cn, errorMessage } from "@/lib/utils"
import { PiStatusDot } from "./usePiSidebar"

/** How long after its last change a session stays in the inbox, unless it waits for the user, is unread, is under way or holds unmerged work. */
const INBOX_AGE_MS = 60 * 60_000

const INBOX_GROUPS = ["Needs you", "Running", "Pinned", "Recent"] as const
type InboxGroup = typeof INBOX_GROUPS[number]

/** The group of a session; a review or merge, the session's waves and its subagents run without the user, so they count as running. */
function inboxGroup({ waiting, failed, running, workspaceJob, mergeFailure, factoryWork, hasSubagents }: SessionStatus, pinned: boolean): InboxGroup {
  if (waiting) return "Needs you"
  if (running || workspaceJob) return "Running"
  if (failed || mergeFailure) return "Needs you"
  if (factoryWork || hasSubagents) return "Running"
  return pinned ? "Pinned" : "Recent"
}

/** What the session waits for the user with, null outside "Needs you". */
function needOf(status: SessionStatus, group: InboxGroup): string | null {
  if (group !== "Needs you") return null
  if (status.waiting) return "Waits for your answer"
  return status.failed ? "The last turn failed" : `Merge failed: ${status.mergeFailure}`
}

/** What a list that holds the session's workspace adds to its status. */
function workspaceStanding(workspace: ThreadWorkspace | null | undefined): Pick<SessionStatus, "workspaceJob" | "mergeFailure"> {
  return workspace ? { workspaceJob: workspaceJob(workspace) ?? undefined, mergeFailure: mergeFailure(workspace) ?? undefined } : {}
}

function isInboxDue(row: SessionRow, { waiting, unread, running, workspaceJob, mergeFailure, factoryWork, hasSubagents }: SessionStatus, isUnmerged: boolean, now: number): boolean {
  const isUnderWay = running || workspaceJob !== undefined || factoryWork !== undefined || hasSubagents === true
  return row.pinned || waiting || unread || isUnderWay || mergeFailure !== undefined || isUnmerged || now - Date.parse(row.updatedAt) < INBOX_AGE_MS
}

const ORDER_READ_MS = 5_000

/**
 * The inbox's rows in the order the sidebar lists them, for keys that step through it.
 * Computed when asked from what is already held, so nothing polls for it; only a list never read yet is read once.
 */
export async function inboxOrder(): Promise<SessionRow[]> {
  const list = sessionRowList({})
  const signal = AbortSignal.timeout(ORDER_READ_MS)
  const [listed, unmergedIds] = await Promise.all([
    list.get() ?? list.load(signal).catch(() => []),
    unmergedThreadsResource.get() ?? unmergedThreadsResource.load(signal).catch(() => []),
  ])
  const unmerged = new Set(unmergedIds)
  const withSubagents = new Set(subagentThreadsResource.get())
  const marks = currentReadMarks()
  const factoryWorkOf = heldSupervisedWork()
  const now = Date.now()
  const groups = new Map<InboxGroup, SessionRow[]>(INBOX_GROUPS.map((group) => [group, []]))
  for (const row of listed) {
    if (row.thread.archived) continue
    const workspace = threadWorkspaceResource(row.key).get()?.workspace
    const status = { ...sessionStatus(row, marks[row.key]), ...workspaceStanding(workspace), factoryWork: factoryWorkOf(row), hasSubagents: withSubagents.has(row.key) }
    if (isInboxDue(row, status, unmerged.has(row.key), now)) groups.get(inboxGroup(status, row.pinned))?.push(row)
  }
  return [...groups.values()].flat()
}

/** Lists the sessions pinned, waiting for the user, unread, running, under review or merge, with a wave at work or unmerged work, or changed within `INBOX_AGE_MS`, none archived, newest first in each group; nothing without one. */
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem) => void }) {
  const { rows: listed } = useSessionRows()
  const statuses = useSessionStatuses(listed)
  const repositories = usePiRepositories()
  const now = useNowMs()
  const { tab, dropItem } = useTab()
  // Hidden at once, until the list shows them archived, so a session restored later comes back
  const [archiving, setArchiving] = useState<ReadonlySet<string>>(() => new Set())
  const archived = new Set(listed.filter((row) => row.thread.archived).map((row) => row.key))
  useResetOnChange(JSON.stringify([...archived]), () => setArchiving((current) => new Set([...current].filter((key) => !archived.has(key)))))
  const [error, setError] = useState("")
  // Of every session, so one whose merge began in its tab is listed too, and watched from then on
  const workspaces = useHeldWorkspaces(listed.map((row) => row.key).sort())
  const unmerged = useUnmergedThreads()
  const factoryWorkOf = useSupervisedWork(listed.filter((row) => !row.thread.archived))
  const statusOf = (row: SessionRow): SessionStatus => ({ ...(statuses.get(row.key) ?? IDLE_SESSION_STATUS), ...workspaceStanding(workspaces.get(row.key)), factoryWork: factoryWorkOf(row) })
  // The row whose name is being typed stays listed in the group it had: another list would remount it and lose the text
  const [renaming, setRenaming] = useState<{ key: string; group: InboxGroup } | null>(null)
  const groupOf = (row: SessionRow) => renaming?.key === row.key ? renaming.group : inboxGroup(statusOf(row), row.pinned)
  const isDue = (row: SessionRow) => renaming?.key === row.key || isInboxDue(row, statusOf(row), unmerged.has(row.key), now)
  const rows = listed.filter((row) => !archived.has(row.key) && !archiving.has(row.key) && isDue(row))
  const { confirmRemoval, dialog } = useUnmergedConfirmation()
  const release = (key: string) => setArchiving((current) => new Set([...current].filter((other) => other !== key)))
  const archive = async (row: SessionRow) => {
    setError("")
    const hide = () => setArchiving((current) => new Set(current).add(row.key))
    // A row the user is likely asked about stays in sight until the answer
    if (!unmerged.has(row.key)) hide()
    try {
      if (!await confirmRemoval(row.key, row.title, "archive")) return release(row.key)
      hide()
      const thread = await archiveSessionRow(row, true)
      // The front tab showing the archived thread falls back to the start page
      if (piThreadOf(tab) === thread.threadId) dropItem()
    } catch (cause) {
      release(row.key)
      setError(errorMessage(cause, "Could not archive this session"))
    }
  }
  /** False keeps the editor open with the typed name. */
  const rename = async (row: SessionRow, title: string) => {
    setError("")
    try {
      await renameSessionRow(row, title)
      return true
    } catch (cause) {
      setError(errorMessage(cause, "Could not rename this session"))
      return false
    }
  }
  if (rows.length === 0 && !error) return dialog

  const groups = Map.groupBy(rows, groupOf)
  return <>{dialog}<section aria-label="Inbox" className="max-h-[40%] shrink-0 space-y-2 overflow-y-auto px-2 pb-2">
    <ErrorText className="px-2 py-1">{error}</ErrorText>
    {INBOX_GROUPS.map((group) => {
      const members = groups.get(group)
      return members && <section key={group} aria-label={group}>
        <h2 className="flex h-7 items-center px-2 text-xs font-medium text-ink-subtle">{group}</h2>
        <ul>
          {members.map((row) => <InboxRow key={row.key} row={row} status={statusOf(row)} need={needOf(statusOf(row), group)} workspace={workspaces.get(row.key) ?? null} isUnmerged={unmerged.has(row.key)} now={now} isFront={piThreadOf(tab) === row.key}
            project={piSessionRepository(row, repositories)?.name ?? shortPath(row.cwd)}
            onOpen={() => onOpenItem?.(threadItem(row.thread, null))} isRenaming={renaming?.key === row.key}
            onStartRename={() => setRenaming({ key: row.key, group })} onRename={(title) => rename(row, title)}
            onEndRename={() => setRenaming((current) => current?.key === row.key ? null : current)} onArchive={() => void archive(row)} />)}
        </ul>
      </section>
    })}
  </section></>
}

interface InboxRowProps {
  row: SessionRow
  status: SessionStatus
  /** Why the session needs the user, on a second line. */
  need: string | null
  workspace: ThreadWorkspace | null
  isUnmerged: boolean
  project: string
  now: number
  isFront: boolean
  isRenaming: boolean
  onOpen: () => void
  onStartRename: () => void
  onRename: (title: string) => Promise<boolean>
  onEndRename: () => void
  onArchive: () => void
}

const ROW_BUTTON_CLASS = "rounded p-1 text-ink-faint transition-colors hover:text-ink"

/** A session on one line, on the grid of the project tree below, with what it needs from the user on a second; a merge shows its circle and time left. Rename and archive cover its end on hover and focus. */
function InboxRow({ row, status, need, workspace, isUnmerged, project, now, isFront, isRenaming, onOpen, onStartRename, onRename, onEndRename, onArchive }: InboxRowProps) {
  useWatchedThreadWorkspace(row.key)
  const isMerging = workspace?.state === "landing"
  const progress = isMerging ? workspace.gate_progress ?? null : null
  const mark = isMerging
    ? <span role="img" aria-label="Merging" className="flex"><LoadingCircle progress={progress} className="h-3 w-3" /></span>
    : <PiStatusDot status={status} isSupervisor={row.thread.isSupervisor} />
  if (isRenaming) {
    return <li className="flex h-7 items-center gap-2 px-2">
      <span className="flex w-3 shrink-0 justify-center">{mark}</span>
      <InlineText value={row.title} label={`Name of ${row.title}`} startEditing onSave={onRename} onDone={onEndRename} />
    </li>
  }
  return <li className={cn("group/card relative rounded-md text-xs transition-colors hover:bg-surface-elevated hover:text-ink has-[:focus-visible]:bg-surface-elevated", isFront ? "bg-surface-elevated text-ink" : "text-ink-muted")}>
    <button onClick={onOpen} aria-current={isFront || undefined}
      className="w-full min-w-0 rounded-md px-2 text-left">
      <span className="flex h-7 min-w-0 items-center">
      <SessionCard density="compact" title={row.title} mark={mark} at={Date.parse(row.updatedAt)} now={now}
        place={<>{row.pinned && <Pin role="img" aria-label="Pinned" className="mr-1 inline h-3 w-3" />}{isUnmerged && <GitBranch role="img" aria-label="Unmerged changes" className="mr-1 inline h-3 w-3" />}{progress && timeLeftMs(progress, now) !== null ? <TimeLeft progress={progress} /> : project}</>} />
      </span>
      {need && <span className="block truncate pb-1.5 pl-6 text-ink-subtle">{need}</span>}
    </button>
    <span className="absolute right-1.5 top-3.5 flex -translate-y-1/2 rounded bg-surface-elevated pl-3 opacity-0 transition-opacity group-hover/card:opacity-100 group-has-[:focus-visible]/card:opacity-100">
      <button onClick={onStartRename} aria-label={`Rename ${row.title}`} className={ROW_BUTTON_CLASS}><Pencil className="h-3 w-3" /></button>
      <button onClick={onArchive} aria-label={`Archive ${row.title}`} className={ROW_BUTTON_CLASS}><Archive className="h-3 w-3" /></button>
    </span>
  </li>
}
