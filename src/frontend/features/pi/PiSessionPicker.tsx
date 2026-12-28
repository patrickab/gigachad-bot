// The Alt+A panel over every Pi coding session: the user's threads (`features/threads/threadSessions`).
// - Previews take the newest page of the transcript once per row version (`readSessionTranscript`) and draw it with `ThreadTranscript`: a
//   thread held live and loaded answers from its live state, every other one is requested
// - Only the highlighted row and its direct neighbours are read, once the highlight rests; leaving them aborts the request
// - Only the `MAX_CACHED_PREVIEWS` most recently used previews are held, a dropped one is read again
// - An archived, restored or deleted row is hidden only while its request runs; after it the shared list, which
//   `archiveSessionRow` and `deleteSessionRow` update, alone decides where a row shows
// - Content search is the engine's thread search; a picked hit opens the thread at it (`focusThreadSearchHit`)
"use client"

import { useEffect, useEffectEvent, useMemo, useRef, useState } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { Pin } from "lucide-react"
import { FloatingPicker, isRemoveRowKey, neighbourKey, PreviewControls, useAltKeyPicker, useProjectFilter, useReportPreview, type PickerGroup } from "@/components/ui/CommandPicker"
import { LoadFailure } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { SESSION_TEXT_WIDTH, SessionCard } from "@/components/ui/SessionCard"
import { useHostAccess } from "@/contexts/SettingsContext"
import { piThreadOf, threadItem, useTab, useTabActive, type WorkspaceItem } from "@/contexts/TabContext"
import { piSessionPlace, piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useUnmergedConfirmation } from "./useUnmergedConfirmation"
import { isSessionNamed, useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import {
  archiveSessionRow, deleteSessionRow, pinSessionRow, readSessionTranscript, searchSessionThreads,
  type PiRepository, type SessionRow, type SessionStatus, type Transcript,
} from "@/lib/client"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { useEventListener } from "@/hooks/useEventListener"
import { useNowMs } from "@/hooks/useNowMs"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { shortPath } from "@/lib/paths"
import { cn, errorMessage, isModKey, isTerminalKeyEvent } from "@/lib/utils"
import { focusThreadSearchHit, type ThreadSearchHit } from "./searchFocus"
import { ThreadTranscript } from "./ThreadTranscript"
import { PiStatusDot } from "./usePiSidebar"

/** How long a moved highlight rests before previews are requested: longer than a held arrow key takes per row, so a row passed by requests nothing. */
const PREVIEW_REST_MS = 50
/** A preview is a picture: its file links open nothing. */
const NO_FILE_LINKS: FileLinks = { base: "", open: () => {} }

/** A row: a session, or one hit of a thread found by its content (`listed`: the thread's hits the search lists, `first` its first row, the one that names the thread). */
interface Entry { row: SessionRow; hit?: ThreadSearchHit; listed?: readonly ThreadSearchHit[]; first?: boolean }

const entryKey = ({ row, hit }: Entry) => (hit ? `${row.key}:${hit.itemId}:${hit.ordinal}` : row.key)

/** A page of a transcript can be large, so only this many previews are held. */
const MAX_CACHED_PREVIEWS = 10

interface Preview { updatedAt: string; transcript: Transcript }

/** The last preview transcript read per row key, with the row version it belongs to, the least recently used first. */
const previews = new Map<string, Preview>()

function cachePreview(key: string, preview: Preview) {
  previews.delete(key)
  previews.set(key, preview)
  if (previews.size > MAX_CACHED_PREVIEWS) previews.delete(previews.keys().next().value!)
}

/** The stop of the project filter that lists archived sessions, which every other stop leaves out. */
const ARCHIVE_STOP = "Archive"

const isArchived = (row: SessionRow) => row.thread.archived

/** Ctrl+P (or Cmd+P), which the app takes from the browser's print dialog. */
const isPinKey = (event: { key: string; ctrlKey: boolean; metaKey: boolean; altKey: boolean; shiftKey: boolean }) =>
  isModKey(event) && !event.altKey && !event.shiftKey && event.key.toLowerCase() === "p"

type RowAction = "archive" | "restore" | "delete"

function runRowAction(row: SessionRow, action: RowAction) {
  return action === "delete" ? deleteSessionRow(row) : archiveSessionRow(row, action === "archive")
}

/**
 * Read the previews of `wanted`, in that order, at once when the picker opens and later once it rests for `PREVIEW_REST_MS`, and abort the reads of all other rows.
 *
 * - A failed row is not read again until `retry` or until it left `wanted`
 * - A read in progress finishes before a newer version of its row is read, so a running thread's preview still arrives
 */
function usePreviewReads(wanted: readonly SessionRow[]) {
  const reads = useRef(new Map<string, AbortController>())
  const [failures, setFailures] = useState<ReadonlyMap<string, string>>(() => new Map())
  const [finishedCount, setFinishedCount] = useState(0)
  const wantedKeys = JSON.stringify(wanted.map((row) => row.key))
  const wantedVersions = JSON.stringify(wanted.map((row) => [row.key, row.updatedAt]))
  const keepFailures = (isKept: (key: string) => boolean) =>
    setFailures((current) => new Map([...current].filter(([key]) => isKept(key))))
  useResetOnChange(wantedKeys, () => keepFailures((key) => wanted.some((row) => row.key === key)))

  const read = (row: SessionRow) => {
    const cached = previews.get(row.key)
    if (cached) cachePreview(row.key, cached)
    const isRead = cached?.updatedAt === row.updatedAt
    if (isRead || reads.current.has(row.key) || failures.has(row.key)) return
    const controller = new AbortController()
    reads.current.set(row.key, controller)
    const finish = () => {
      reads.current.delete(row.key)
      setFinishedCount((count) => count + 1)
    }
    readSessionTranscript(row, controller.signal).then(
      (transcript) => {
        if (controller.signal.aborted) return
        cachePreview(row.key, { updatedAt: row.updatedAt, transcript })
        finish()
      },
      (cause: unknown) => {
        if (controller.signal.aborted) return
        setFailures((current) => new Map(current).set(row.key, errorMessage(cause, "Could not load the preview")))
        finish()
      },
    )
  }
  const readWanted = useEffectEvent(() => wanted.forEach(read))
  const abortUnwanted = useEffectEvent(() => {
    for (const [key, controller] of reads.current) {
      if (wanted.some((row) => row.key === key)) continue
      controller.abort()
      reads.current.delete(key)
    }
  })

  useEffect(() => abortUnwanted(), [wantedKeys])
  const hasOpened = useRef(false)
  useEffect(() => {
    const restMs = hasOpened.current ? PREVIEW_REST_MS : 0
    const timer = setTimeout(() => {
      hasOpened.current = true
      readWanted()
    }, restMs)
    return () => clearTimeout(timer)
  }, [wantedVersions, finishedCount, failures])
  useEffect(() => {
    const inProgress = reads.current
    return () => {
      inProgress.forEach((controller) => controller.abort())
      inProgress.clear()
    }
  }, [])

  return { failures, retry: (retried: string) => keepFailures((key) => key !== retried) }
}

/** A picker preview of a row that need not be open: its transcript, shown like its tab; nothing attaches or streams. */
function SessionPreview({ row, neighbours }: { row: SessionRow; neighbours: readonly SessionRow[] }) {
  const { failures, retry } = usePreviewReads([row, ...neighbours])
  const failure = failures.get(row.key)
  // An older version stays on screen while a newer one is read, so the reader's scroll stays
  const transcript = previews.get(row.key)?.transcript
  useReportPreview(transcript !== undefined)
  return <div className="relative flex h-full w-full flex-col overflow-hidden">
    {failure && <PreviewControls><LoadFailure message={failure} onRetry={() => retry(row.key)} /></PreviewControls>}
    {transcript && <ThreadTranscript transcript={transcript} fileLinks={NO_FILE_LINKS} />}
  </div>
}

function snippetText(hit: ThreadSearchHit): string {
  return hit.snippet.replace(/\s+/g, " ").trim()
}

function SessionRowView({ entry: { row, hit, first = true }, status, repositories, now }: { entry: Entry; status: SessionStatus | undefined; repositories: readonly PiRepository[]; now: number }) {
  if (hit && !first) {
    return <span className={cn("ml-3.5 truncate py-0.5 text-[10px] text-ink-subtle", SESSION_TEXT_WIDTH)}>{snippetText(hit)}</span>
  }
  return <SessionCard title={row.title} mark={status ? <PiStatusDot status={status} isSupervisor={row.thread.isSupervisor} /> : null} at={Date.parse(row.updatedAt)} now={now}
    snippet={hit && snippetText(hit)}
    place={<>
      {row.pinned && <Pin role="img" aria-label="Pinned" className="h-3 w-3 shrink-0 self-center" />}
      <span className="min-w-0 truncate">{piSessionPlace(row, repositories)}</span>
    </>} />
}

/**
 * Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's thread highlighted; a hovered session previews its transcript.
 *
 * - Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
 * - Typing filters by title and directory and searches the threads' transcripts, matches show their snippet
 * - A content match lists the thread's hits, picking one opens the thread at that hit (`focusThreadSearchHit`)
 * - Picking a session opens it, or switches to the tab already showing it
 * - Ctrl+P pins or unpins the highlighted row, with the panel closed the front tab's thread; a pinned one stays in the sidebar's inbox
 * - Delete at the search's end arms the highlighted row: Delete again deletes it, `a` archives it, any other key disarms. The front tab showing it falls back to the start page, the picker stays open
 * - The last Tab stop, Archive, lists the archived sessions; picking one restores it (back to the other stops) and opens it
 */
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void }) {
  const hostAccess = useHostAccess()
  const { rows: listed, loading: isListLoading, error: listError, retry: retryList } = useSessionRows()
  const statuses = useSessionStatuses(listed)
  const repositories = usePiRepositories()
  const now = useNowMs()
  const { tab, dropItem } = useTab()
  const [query, setQuery] = useState("")
  // Keys of the rows whose archive, restore or delete runs, hidden at once
  const [changing, setChanging] = useState<ReadonlySet<string>>(() => new Set())
  // The row Delete armed: the next Delete or `a` acts on it, only while it is still the highlighted one
  const [armed, setArmed] = useState<string | null>(null)
  const [actionError, setActionError] = useState("")
  const search = useDebouncedSearch(query.trim(), searchSessionThreads)
  const { open, show, close } = useAltKeyPicker("a", hostAccess)
  const projectOf = (row: SessionRow) => piSessionRepository(row, repositories)?.name ?? shortPath(row.cwd)
  // Projects by last use: the list is newest first, so first appearance orders them
  const projects = [...new Set(listed.filter((row) => !isArchived(row)).map(projectOf))]
  const filter = useProjectFilter(projects, [ARCHIVE_STOP])
  const inArchive = filter.active === ARCHIVE_STOP
  const inProject = (row: SessionRow) => isArchived(row) === inArchive && !changing.has(row.key)
    && (filter.active === null || inArchive || projectOf(row) === filter.active)
  useResetOnChange(open, (isOpen) => { if (!isOpen) { setQuery(""); filter.reset(); setArmed(null); setActionError("") } })
  const rowsByKey = useMemo(() => new Map(listed.map((row) => [row.key, row])), [listed])
  const togglePin = async (row: SessionRow) => {
    setActionError("")
    try {
      await pinSessionRow(row, !row.pinned)
    } catch (cause) {
      setActionError(errorMessage(cause, `Could not ${row.pinned ? "unpin" : "pin"} this session`))
      // The panel is where the error shows, also for a press while it was closed
      show()
    }
  }
  const { confirmRemoval, dialog } = useUnmergedConfirmation()
  /** Rows whose removal is under way, the check for unmerged work included: pressing the keys again starts no second one. */
  const removing = useRef(new Set<string>())
  const tabActive = useTabActive()
  // The open panel handles the key itself, for its highlighted row; in another picker or a modal it means nothing
  useEventListener("window", "keydown", (event) => {
    if (!isPinKey(event) || isTerminalKeyEvent(event) || (event.target instanceof Element && event.target.closest('[data-floating-picker], [aria-modal="true"]'))) return
    const front = rowsByKey.get(piThreadOf(tab) ?? "")
    if (!front) return
    event.preventDefault()
    if (!event.repeat) void togglePin(front)
  }, { active: tabActive && hostAccess && !open, capture: true })
  if (!hostAccess || !open) return dialog

  const rows = listed.filter(inProject)
  const changeRow = async (row: SessionRow, action: RowAction) => {
    setChanging((current) => new Set(current).add(row.key))
    try {
      await runRowAction(row, action)
    } finally {
      setChanging((current) => new Set([...current].filter((key) => key !== row.key)))
    }
  }
  const remove = async (row: SessionRow, action: "archive" | "delete", onConfirmed: () => void) => {
    if (removing.current.has(row.key)) return
    removing.current.add(row.key)
    setActionError("")
    try {
      if (!await confirmRemoval(row.key, row.title, action)) return
      onConfirmed()
      await changeRow(row, action)
      // The front tab showing the removed thread falls back to the start page
      if (piThreadOf(tab) === row.key) dropItem()
    } catch (cause) {
      setActionError(errorMessage(cause, `Could not ${action} this session`))
    } finally {
      removing.current.delete(row.key)
    }
  }
  const openRow = async (row: SessionRow) => {
    setActionError("")
    try {
      // An archived session is restored by opening it
      if (isArchived(row)) await changeRow(row, "restore")
      onOpenItem(threadItem(row.thread, null))
    } catch (cause) {
      setActionError(errorMessage(cause, "Could not open this session"))
    }
  }

  const isSearching = query.trim() !== ""
  const groups: PickerGroup<Entry>[] = []
  if (isSearching) {
    const named = rows.filter((row) => isSessionNamed(row, query))
    const shown = new Set(named.map((row) => row.key))
    const found = (search.hits ?? []).flatMap((result) => {
      const row = rowsByKey.get(result.threadId)
      const isListed = row !== undefined && !shown.has(row.key) && inProject(row)
      return isListed && result.hits.length > 0 ? [{ row, hits: result.hits }] : []
    })
    groups.push(
      { key: "named", label: "Sessions", items: named.map((row) => ({ row })) },
      { key: "content", label: "Content", items: found.flatMap(({ row, hits }) => hits.map((hit, index): Entry => ({ row, hit, listed: hits, first: index === 0 }))) },
    )
  } else {
    groups.push({ key: "all", items: rows.map((row) => ({ row })) })
  }
  // A failed list without rows takes the list's place, else it would look empty
  const isListMissing = listError !== null && listed.length === 0
  const error = actionError || search.error || (isListMissing ? "" : listError)
  const isLoading = isListLoading || (isSearching && search.hits === null)
  const rowState = isLoading ? "loading" : search.error ? "failed" : "complete"

  return <>{dialog}<FloatingPicker<Entry>
    label="Agents"
    kind="sessions"
    rowState={rowState}
    onClose={close}
    groups={groups}
    itemKey={entryKey}
    initialKey={piThreadOf(tab) ?? undefined}
    searchPlaceholder="Search sessions…"
    query={query}
    onQueryChange={setQuery}
    header={error || filter.bar || armed
      ? <>
        {error && <ErrorText className="text-[10px]">{error}</ErrorText>}
        {armed && <span className="text-[10px] text-ink-subtle">Delete again to delete{inArchive ? "" : ", a to archive"}</span>}
        {filter.bar}
      </>
      : undefined}
    emptyText={isSearching && search.hits === null ? "Searching…" : "No sessions"}
    renderItem={(entry) => <SessionRowView entry={entry} status={statuses.get(entry.row.key)} repositories={repositories} now={now} />}
    renderPreview={(entry, neighbours) => <SessionPreview row={entry.row} neighbours={neighbours.map((neighbour) => neighbour.row)} />}
    previewHasControls
    failure={isListMissing && <div onMouseDown={(event) => event.preventDefault()}><LoadFailure message={listError} onRetry={retryList} /></div>}
    onKeyDown={(event, entry, list) => {
      if (filter.onKeyDown(event)) return true
      const key = entry ? entryKey(entry) : null
      const wasArmed = armed !== null && armed === key
      if (armed !== null) setArmed(null)
      if (isPinKey(event)) {
        event.preventDefault()
        if (entry && !event.repeat) void togglePin(entry.row)
        return true
      }
      if (!entry || key === null) return false
      const isDelete = isRemoveRowKey(event)
      const isArchive = event.key === "a" && !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey && !inArchive
      if (!isDelete && !(wasArmed && isArchive)) return false
      event.preventDefault()
      if (!wasArmed) {
        setArmed(key)
        return true
      }
      const neighbour = neighbourKey(list, key)
      void remove(entry.row, isDelete ? "delete" : "archive", () => { if (neighbour) list.highlight(neighbour) })
      return true
    }}
    onPick={(entry) => {
      const { row, hit } = entry
      if (hit) focusThreadSearchHit(row.key, query.trim(), hit, entry.listed)
      void openRow(row)
      return true
    }}
  /></>
}
