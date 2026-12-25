// The sidebar's inbox: the sessions of the last hour and older ones waiting, unread or under way, grouped by what they need, each with an archive button.
// - Watches the workspace of every session it lists, to show its review or merge: one shared poll per thread, only while the sidebar is open
import { useState } from "react"
import { Archive } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { SessionCard } from "@/components/ui/SessionCard"
import { piThreadOf, threadItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import { useWatchedThreadWorkspace, useWorkspaceJobs } from "@/features/threads/threadWorkspace"
import { useNowMs } from "@/hooks/useNowMs"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { archiveSessionRow, IDLE_SESSION_STATUS, type SessionRow, type SessionStatus } from "@/lib/client"
import { shortPath } from "@/lib/paths"
import { cn, errorMessage } from "@/lib/utils"
import { PiStatusDot, piSessionRepository, usePiRepositories } from "./usePiSidebar"

/** How long after its last change a session stays in the inbox, unless it waits for the user, is unread or is under way. */
const INBOX_AGE_MS = 60 * 60_000

const INBOX_GROUPS = ["Needs you", "Running", "Recent"] as const

/** The group of a session; a review or merge runs without the user, so it counts as running. */
function inboxGroup({ waiting, failed, running, workspaceJob }: SessionStatus): typeof INBOX_GROUPS[number] {
  if (waiting) return "Needs you"
  if (running || workspaceJob) return "Running"
  return failed ? "Needs you" : "Recent"
}

/** Lists the sessions waiting for the user, unread, running, under review or merge, or changed within `INBOX_AGE_MS`, none archived, newest first in each group; nothing without one. */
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
  const jobs = useWorkspaceJobs(listed.map((row) => row.key).sort())
  const statusOf = (row: SessionRow): SessionStatus => ({ ...(statuses.get(row.key) ?? IDLE_SESSION_STATUS), workspaceJob: jobs.get(row.key) })
  const isDue = (row: SessionRow) => {
    const { waiting, unread, running, workspaceJob } = statusOf(row)
    return waiting || unread || running || workspaceJob !== undefined || now - Date.parse(row.updatedAt) < INBOX_AGE_MS
  }
  const rows = listed.filter((row) => !archived.has(row.key) && !archiving.has(row.key) && isDue(row))
  const release = (key: string) => setArchiving((current) => new Set([...current].filter((other) => other !== key)))
  const archive = async (row: SessionRow) => {
    setError("")
    setArchiving((current) => new Set(current).add(row.key))
    try {
      const thread = await archiveSessionRow(row, true)
      // The front tab showing the archived thread falls back to the start page
      if (piThreadOf(tab) === thread.threadId) dropItem()
    } catch (cause) {
      release(row.key)
      setError(errorMessage(cause, "Could not archive this session"))
    }
  }
  if (rows.length === 0 && !error) return null

  const groups = Map.groupBy(rows, (row) => inboxGroup(statusOf(row)))
  return <section aria-label="Inbox" className="max-h-[40%] shrink-0 space-y-2 overflow-y-auto px-2 pb-2">
    <ErrorText className="px-2 py-1">{error}</ErrorText>
    {INBOX_GROUPS.map((group) => {
      const members = groups.get(group)
      return members && <section key={group} aria-label={group}>
        <h2 className="flex h-7 items-center px-2 text-xs font-medium text-ink-subtle">{group}</h2>
        <ul>
          {members.map((row) => <InboxRow key={row.key} row={row} status={statusOf(row)} now={now} isFront={piThreadOf(tab) === row.key}
            project={piSessionRepository(row, repositories)?.name ?? shortPath(row.cwd)}
            onOpen={() => onOpenItem?.(threadItem(row.thread, null))} onArchive={() => void archive(row)} />)}
        </ul>
      </section>
    })}
  </section>
}

interface InboxRowProps {
  row: SessionRow
  status: SessionStatus
  project: string
  now: number
  isFront: boolean
  onOpen: () => void
  onArchive: () => void
}

/** A session on one line, on the grid of the project tree below; the archive button covers the age on hover and focus. */
function InboxRow({ row, status, project, now, isFront, onOpen, onArchive }: InboxRowProps) {
  useWatchedThreadWorkspace(row.key)
  return <li className={cn("group/card relative rounded-md text-xs transition-colors hover:bg-surface-elevated hover:text-ink has-[:focus-visible]:bg-surface-elevated", isFront ? "bg-surface-elevated text-ink" : "text-ink-muted")}>
    <button onClick={onOpen} aria-current={isFront || undefined}
      className="flex h-7 w-full min-w-0 items-center rounded-md px-2 text-left focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
      <SessionCard density="compact" title={row.title} mark={<PiStatusDot status={status} />} place={project} at={Date.parse(row.updatedAt)} now={now} />
    </button>
    <button onClick={onArchive} aria-label={`Archive ${row.title}`}
      className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded bg-surface-elevated py-1 pl-3 pr-1 text-ink-faint opacity-0 transition-colors hover:text-ink group-hover/card:opacity-100 group-has-[:focus-visible]/card:opacity-100 focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
      <Archive className="h-3 w-3" />
    </button>
  </li>
}
