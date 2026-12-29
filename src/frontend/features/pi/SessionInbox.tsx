// The sidebar's inbox: the recent sessions and those that still need attention, grouped by what they need.
// Unmerged work keeps its session listed: its idle worktree is released, and nothing else would tell of its branch.
import { useState } from "react"
import { Archive, ChevronRight, GitBranch, Pencil, Pin } from "lucide-react"
import { Collapse } from "@/components/ui/Collapse"
import { ErrorText } from "@/components/ui/ErrorText"
import { InlineText } from "@/components/ui/InlineText"
import { ListRow } from "@/components/ui/ListRow"
import { piThreadOf, threadItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { heldSupervisedWork, useSupervisedWork } from "@/features/threads/useSupervisedWork"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import { useUnmergedConfirmation } from "./useUnmergedConfirmation"
import { useUnmergedThreads, useHeldWorkspaces, useWatchedThreadWorkspace, workspaceJob } from "@/features/threads/threadWorkspace"
import { TimeLeft, timeLeftMs } from "@/features/threads/WorkspaceProgress"
import { mergeFailure } from "@/features/threads/mergeSteps"
import { useStoredJson } from "@/hooks/useStoredJson"
import { useNowMs } from "@/hooks/useNowMs"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { archiveSessionRow, currentReadMarks, IDLE_SESSION_STATUS, renameSessionRow, sessionRowsResource, sessionStatus, subagentThreadsResource, threadWorkspaceResource, unmergedThreadsResource, type SessionRow, type SessionStatus } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { shortPath } from "@/lib/paths"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"
import { cn, compactElapsed, errorMessage } from "@/lib/utils"
import { PiStatusDot } from "./usePiSidebar"

const INBOX_AGE_MS = 60 * 60_000

const INBOX_GROUPS = ["Needs you", "Running", "Pinned", "Recent"] as const
type InboxGroup = typeof INBOX_GROUPS[number]

const parseShutGroups = (raw: unknown): InboxGroup[] => Array.isArray(raw) ? INBOX_GROUPS.filter((group) => raw.includes(group)) : []

// Reviews, merges, waves and subagents run without the user, so they count as running
function inboxGroup({ waiting, failed, running, workspaceJob, mergeFailure, factoryWork, hasSubagents }: SessionStatus, pinned: boolean): InboxGroup {
  if (waiting) return "Needs you"
  if (running || workspaceJob) return "Running"
  if (failed || mergeFailure) return "Needs you"
  if (factoryWork || hasSubagents) return "Running"
  return pinned ? "Pinned" : "Recent"
}

function needOf(status: SessionStatus, group: InboxGroup): string | null {
  if (group !== "Needs you") return null
  if (status.waiting) return "Waits for your answer"
  return status.failed ? "The last turn failed" : `Merge failed: ${status.mergeFailure}`
}

function workspaceStanding(workspace: ThreadWorkspace | null | undefined): Pick<SessionStatus, "workspaceJob" | "mergeFailure"> {
  return workspace ? { workspaceJob: workspaceJob(workspace) ?? undefined, mergeFailure: mergeFailure(workspace) ?? undefined } : {}
}

function isInboxDue(row: SessionRow, { waiting, unread, running, workspaceJob, mergeFailure, factoryWork, hasSubagents }: SessionStatus, isUnmerged: boolean, now: number): boolean {
  const isUnderWay = running || workspaceJob !== undefined || factoryWork !== undefined || hasSubagents === true
  return row.pinned || waiting || unread || isUnderWay || mergeFailure !== undefined || isUnmerged || now - Date.parse(row.updatedAt) < INBOX_AGE_MS
}

const ORDER_READ_MS = 5_000

/** The inbox's rows in the sidebar's order, from what is already held; a list never read is read once. */
export async function inboxOrder(): Promise<SessionRow[]> {
  const signal = AbortSignal.timeout(ORDER_READ_MS)
  const [listed, unmergedIds] = await Promise.all([
    sessionRowsResource.get() ?? sessionRowsResource.load(signal).catch(() => []),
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

/** Unarchived sessions only, newest first in each group; nothing without one. */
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
  const [shutGroups, updateShutGroups] = useStoredJson(DEVICE_SETTINGS.inboxGroups.key, parseShutGroups)
  const toggleGroup = (group: InboxGroup) => updateShutGroups((latest) => latest.includes(group) ? latest.filter((other) => other !== group) : [...latest, group])
  // Of every session, so one whose merge began in its tab is listed too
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
  // False keeps the editor open with the typed name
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
      const isOpen = !shutGroups.includes(group)
      return members && <section key={group} aria-label={group}>
        <h2>
          <button type="button" aria-expanded={isOpen} onClick={() => toggleGroup(group)} className="flex h-7 w-full items-center gap-2 rounded px-2 text-xs font-medium text-ink-subtle transition-colors hover:text-ink">
            <ChevronRight aria-hidden className={cn("h-3 w-3 shrink-0 transition-transform", isOpen && "rotate-90")} />
            {group}
            {!isOpen && <span className="text-[10px] tabular-nums text-ink-faint">{members.length}</span>}
          </button>
        </h2>
        <Collapse open={isOpen}><ul>
          {members.map((row) => <InboxRow key={row.key} row={row} status={statusOf(row)} need={needOf(statusOf(row), group)} workspace={workspaces.get(row.key) ?? null} isUnmerged={unmerged.has(row.key)} now={now} isFront={piThreadOf(tab) === row.key}
            project={piSessionRepository(row, repositories)?.name ?? shortPath(row.cwd)}
            onOpen={() => onOpenItem?.(threadItem(row.thread, null))} isRenaming={renaming?.key === row.key}
            onStartRename={() => setRenaming({ key: row.key, group })} onRename={(title) => rename(row, title)}
            onEndRename={() => setRenaming((current) => current?.key === row.key ? null : current)} onArchive={() => void archive(row)} />)}
        </ul></Collapse>
      </section>
    })}
  </section></>
}

interface InboxRowProps {
  row: SessionRow
  status: SessionStatus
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

function InboxRow({ row, status, need, workspace, isUnmerged, project, now, isFront, isRenaming, onOpen, onStartRename, onRename, onEndRename, onArchive }: InboxRowProps) {
  useWatchedThreadWorkspace(row.key)
  const progress = workspace?.state === "landing" ? workspace.gate_progress ?? null : null
  const mark = <PiStatusDot status={status} isSupervisor={row.thread.isSupervisor} progress={progress} />
  if (isRenaming) {
    return <li className="flex h-7 items-center gap-2 px-2">
      <span className="flex w-3 shrink-0 justify-center">{mark}</span>
      <InlineText value={row.title} label={`Name of ${row.title}`} startEditing onSave={onRename} onDone={onEndRename} />
    </li>
  }
  return <li>
    <ListRow title={row.title} mark={mark} isShown={isFront} onOpen={onOpen} note={need} end={compactElapsed(Date.parse(row.updatedAt), now)}
      meta={<>{row.pinned && <Pin role="img" aria-label="Pinned" className="mr-1 inline h-3 w-3" />}{isUnmerged && <GitBranch role="img" aria-label="Unmerged changes" className="mr-1 inline h-3 w-3" />}{progress && timeLeftMs(progress, now) !== null ? <TimeLeft progress={progress} /> : project}</>}
      actions={[{ icon: Pencil, label: `Rename ${row.title}`, onClick: onStartRename }, { icon: Archive, label: `Archive ${row.title}`, onClick: onArchive }]} />
  </li>
}
