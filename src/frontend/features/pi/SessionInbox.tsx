// The sidebar's inbox: the sessions of the last hour and those waiting for the user, as the cards the Alt+A panel shows, each with an archive button.
import { useState } from "react"
import { Archive } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { piThreadOf, threadItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import { useNowMs } from "@/hooks/useNowMs"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { archiveSessionRow, type SessionRow } from "@/lib/client"
import { cn, errorMessage } from "@/lib/utils"
import { SessionCard } from "./SessionCard"
import { usePiRepositories } from "./usePiSidebar"

/** How long after its last change a session stays in the inbox, unless it waits for the user. */
const INBOX_AGE_MS = 60 * 60_000

/** Lists the sessions waiting for the user or changed within `INBOX_AGE_MS`, none archived, newest first; nothing without one. */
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
  const isDue = (row: SessionRow) => row.thread.status === "waiting" || now - Date.parse(row.updatedAt) < INBOX_AGE_MS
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

  return <section aria-label="Inbox" className="max-h-[40%] shrink-0 overflow-y-auto px-2 pb-2">
    <ErrorText className="px-2 py-1">{error}</ErrorText>
    <ul>
      {rows.map((row) => {
        const isFront = piThreadOf(tab) === row.key
        return <li key={row.key} className={cn("group/card relative rounded-md text-xs transition-colors hover:bg-surface-elevated hover:text-ink", isFront ? "bg-surface-elevated text-ink" : "text-ink-muted")}>
          <button onClick={() => onOpenItem?.(threadItem(row.thread, null))} aria-current={isFront || undefined}
            className="flex w-full min-w-0 rounded-md py-1 pl-2 pr-7 text-left focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
            <SessionCard row={row} status={statuses.get(row.key)} repositories={repositories} now={now} />
          </button>
          <button onClick={() => void archive(row)} aria-label={`Archive ${row.title}`}
            className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-1 text-ink-faint opacity-0 transition-colors hover:text-ink group-hover/card:opacity-100 focus-visible:opacity-100 focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
            <Archive className="h-3 w-3" />
          </button>
        </li>
      })}
    </ul>
  </section>
}
