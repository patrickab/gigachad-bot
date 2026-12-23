// The Alt+A panel over every Pi coding session: the user's threads (`features/threads/threadSessions`).
// - Previews read the whole transcript once per row version (`readSessionTranscript`) and draw it with `ThreadTranscript`
// - Only the highlighted row and its direct neighbours are read, once the highlight rests; leaving them aborts the request
// - Content search is the engine's thread search; a picked hit opens the thread at it (`focusThreadSearchHit`)
"use client"

import { useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { FloatingPicker, isRemoveRowKey, neighbourKey, PreviewControls, useAltKeyPicker, useProjectFilter, type PickerGroup } from "@/components/ui/CommandPicker"
import { LoadFailure } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { useHostAccess } from "@/contexts/SettingsContext"
import { piThreadOf, threadItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import {
  archiveSessionRow, deleteSessionRow, readSessionTranscript, searchSessionThreads,
  type PiRepository, type SessionRow, type SessionStatus, type Transcript,
} from "@/lib/client"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { useNowMs } from "@/hooks/useNowMs"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { abbreviatePath, shortPath } from "@/lib/paths"
import { cn, compactElapsed, errorMessage } from "@/lib/utils"
import { focusThreadSearchHit, type ThreadSearchHit } from "./searchFocus"
import { ThreadTranscript } from "./ThreadTranscript"
import { PiStatusDot, piSessionRepository, piSessionWorktree, usePiRepositories } from "./usePiSidebar"

/** Widest a row's title and its details line get, one value so both edges line up. */
const ROW_TEXT_WIDTH = "max-w-[16rem]"
/** How long the highlight rests before previews are requested, so a row passed by requests nothing. */
const PREVIEW_REST_MS = 150
/** A preview is a picture: its file links open nothing. */
const NO_FILE_LINKS: FileLinks = { base: "", open: () => {} }

/** A row: a session, or one hit of a thread found by its content (`listed`: the thread's hits the search lists, `first` its first row, the one that names the thread). */
interface Entry { row: SessionRow; hit?: ThreadSearchHit; listed?: readonly ThreadSearchHit[]; first?: boolean }

const entryKey = ({ row, hit }: Entry) => (hit ? `${row.key}:${hit.itemId}:${hit.ordinal}` : row.key)

/** The last preview transcript read per row key, with the row version it belongs to. */
const previews = new Map<string, { updatedAt: string; transcript: Transcript }>()

/** The stop of the project filter that lists archived sessions, which every other stop leaves out. */
const ARCHIVE_STOP = "Archive"

const isArchived = (row: SessionRow) => row.thread.archived

/**
 * Read the previews of `wanted`, in that order, once it rests for `PREVIEW_REST_MS`, and abort the reads of all other rows.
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
    const isRead = previews.get(row.key)?.updatedAt === row.updatedAt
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
        previews.set(row.key, { updatedAt: row.updatedAt, transcript })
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
  useEffect(() => {
    const timer = setTimeout(readWanted, PREVIEW_REST_MS)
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
  return <div className="relative flex h-full w-full flex-col overflow-hidden">
    {failure && <PreviewControls><LoadFailure message={failure} onRetry={() => retry(row.key)} /></PreviewControls>}
    {transcript && <ThreadTranscript transcript={transcript} fileLinks={NO_FILE_LINKS} />}
  </div>
}

/** `path` whole while it fits its box, else abbreviated to its first and last dir. */
function FittedPath({ path }: { path: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const [short, setShort] = useState(false)
  useLayoutEffect(() => {
    const element = ref.current
    if (!element) return
    const fit = () => {
      element.textContent = path
      const overflows = element.scrollWidth > element.clientWidth
      element.textContent = overflows ? abbreviatePath(path) : path
      setShort(overflows)
    }
    fit()
    if (typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(fit)
    observer.observe(element)
    return () => observer.disconnect()
  }, [path])
  return <span ref={ref} className="min-w-0 flex-1 truncate">{short ? abbreviatePath(path) : path}</span>
}

function snippetText(hit: ThreadSearchHit): string {
  return hit.snippet.replace(/\s+/g, " ").trim()
}

function SessionRowView({ entry: { row, hit, first = true }, status, repositories, now }: { entry: Entry; status: SessionStatus | undefined; repositories: readonly PiRepository[]; now: number }) {
  const worktree = piSessionWorktree(row, piSessionRepository(row, repositories))
  if (hit && !first) {
    return <span className={cn("ml-3.5 truncate py-0.5 text-[10px] text-ink-subtle", ROW_TEXT_WIDTH)}>{snippetText(hit)}</span>
  }
  return <span className="flex min-w-0 flex-1 flex-col py-0.5">
    <span className="flex min-w-0 items-center gap-2">
      <span className="flex w-1.5 shrink-0 justify-center">{status && <PiStatusDot status={status} />}</span>
      <span className={cn("truncate leading-5", ROW_TEXT_WIDTH)}>{row.title}</span>
    </span>
    {hit
      ? <span className={cn("ml-3.5 truncate text-[10px] text-ink-subtle", ROW_TEXT_WIDTH)}>{snippetText(hit)}</span>
      : <span className={cn("ml-3.5 flex min-w-0 gap-2 text-[10px] tabular-nums text-ink-subtle", ROW_TEXT_WIDTH)}>
        <span className="w-6 shrink-0">{compactElapsed(Date.parse(row.updatedAt), now)}</span>
        <FittedPath path={shortPath(row.cwd)} />
        {worktree && <span className="max-w-[6rem] shrink-0 truncate">{worktree}</span>}
      </span>}
  </span>
}

/**
 * Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's thread highlighted; a hovered session previews its transcript.
 *
 * - Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
 * - Typing filters by title and directory and searches the threads' transcripts, matches show their snippet
 * - A content match lists the thread's hits, picking one opens the thread at that hit (`focusThreadSearchHit`)
 * - Picking a session opens it, or switches to the tab already showing it
 * - Delete at the search's end arms the highlighted row: Delete again deletes it, `a` archives it, any other key disarms. The front tab showing it falls back to the start page, the picker stays open
 * - The last Tab stop, Archive, lists the archived sessions; picking one restores it (back to the other stops) and opens it
 */
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void }) {
  const hostAccess = useHostAccess()
  const { rows: listed, error: listError, retry: retryList } = useSessionRows()
  const statuses = useSessionStatuses(listed)
  const repositories = usePiRepositories()
  const now = useNowMs()
  const { tab, dropItem } = useTab()
  const [query, setQuery] = useState("")
  // Rows being removed from the list they are in, hidden at once: `<key>|<archived>`, so a restored row shows in its new list
  const [removing, setRemoving] = useState<ReadonlySet<string>>(() => new Set())
  // The row Delete armed: the next Delete or `a` acts on it, only while it is still the highlighted one
  const [armed, setArmed] = useState<string | null>(null)
  const [actionError, setActionError] = useState("")
  const search = useDebouncedSearch(query.trim(), searchSessionThreads)
  const { open, close } = useAltKeyPicker("a", hostAccess)
  const projectOf = (row: SessionRow) => piSessionRepository(row, repositories)?.name ?? shortPath(row.cwd)
  // Projects by last use: the list is newest first, so first appearance orders them
  const projects = [...new Set(listed.filter((row) => !isArchived(row)).map(projectOf))]
  const filter = useProjectFilter(projects, [ARCHIVE_STOP])
  const inArchive = filter.active === ARCHIVE_STOP
  const removingKey = (row: SessionRow) => `${row.key}|${isArchived(row)}`
  const inProject = (row: SessionRow) => isArchived(row) === inArchive && !removing.has(removingKey(row))
    && (filter.active === null || inArchive || projectOf(row) === filter.active)
  useResetOnChange(open, (isOpen) => { if (!isOpen) { setQuery(""); filter.reset(); setArmed(null) } })
  const rowsByKey = useMemo(() => new Map(listed.map((row) => [row.key, row])), [listed])
  if (!hostAccess || !open) return null

  const rows = listed.filter(inProject)
  const remove = async (row: SessionRow, action: "archive" | "delete") => {
    setActionError("")
    const hidden = removingKey(row)
    setRemoving((current) => new Set(current).add(hidden))
    try {
      const thread = await (action === "archive" ? archiveSessionRow(row, true) : deleteSessionRow(row))
      // The front tab showing the removed thread falls back to the start page
      if (piThreadOf(tab) === thread.threadId) dropItem()
    } catch (cause) {
      setRemoving((current) => new Set([...current].filter((key) => key !== hidden)))
      setActionError(errorMessage(cause, `Could not ${action} this session`))
    }
  }
  const openRow = async (row: SessionRow) => {
    setActionError("")
    const hidden = removingKey(row)
    try {
      // An archived session is restored by opening it
      const thread = isArchived(row) ? await archiveSessionRow(row, false) : row.thread
      if (isArchived(row)) setRemoving((current) => new Set(current).add(hidden))
      onOpenItem(threadItem(thread, null))
    } catch (cause) {
      setActionError(errorMessage(cause, "Could not open this session"))
    }
  }

  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  const groups: PickerGroup<Entry>[] = []
  if (words.length > 0) {
    const named = rows.filter((row) => {
      const text = [row.title, row.cwd].join(" ").toLowerCase()
      return words.every((word) => text.includes(word))
    })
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

  return <FloatingPicker<Entry>
    label="Agents"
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
    emptyText={words.length > 0 && search.hits === null ? "Searching…" : "No sessions"}
    renderItem={(entry) => <SessionRowView entry={entry} status={statuses.get(entry.row.key)} repositories={repositories} now={now} />}
    renderPreview={(entry, neighbours) => <SessionPreview row={entry.row} neighbours={neighbours.map((neighbour) => neighbour.row)} />}
    previewHasControls
    failure={isListMissing && <div onMouseDown={(event) => event.preventDefault()}><LoadFailure message={listError} onRetry={retryList} /></div>}
    onKeyDown={(event, entry, list) => {
      if (filter.onKeyDown(event)) return true
      const key = entry ? entryKey(entry) : null
      const wasArmed = armed !== null && armed === key
      if (armed !== null) setArmed(null)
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
      if (neighbour) list.highlight(neighbour)
      void remove(entry.row, isDelete ? "delete" : "archive")
      return true
    }}
    onPick={(entry) => {
      const { row, hit } = entry
      if (hit) focusThreadSearchHit(row.key, query.trim(), hit, entry.listed)
      void openRow(row)
      return true
    }}
  />
}
