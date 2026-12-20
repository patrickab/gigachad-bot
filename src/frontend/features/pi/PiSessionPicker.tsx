// The Alt+A panel over every Pi coding session: the user's threads and the interactive session files not imported yet
// (`features/threads/threadSessions`). Picking a file's row imports it, then opens its thread.
// - Previews read the whole transcript once per row version (`readSessionTranscript`) and draw it with `ThreadTranscript`
// - Content search is the engine's thread search; a picked hit opens the thread at it (`focusThreadSearchHit`)
"use client"

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { FloatingPicker, isRemoveRowKey, neighbourKey, useAltKeyPicker, useProjectFilter, type PickerGroup } from "@/components/ui/CommandPicker"
import { ErrorText } from "@/components/ui/ErrorText"
import { useHostAccess } from "@/contexts/SettingsContext"
import { piThreadOf, threadItem, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import {
  archiveSessionRow, deleteSessionRow, readSessionTranscript, searchSessionThreads, threadOfRow,
  type PiRepository, type SessionRow, type SessionStatus, type Transcript,
} from "@/lib/client"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { useLoaded } from "@/hooks/useLoaded"
import { useNowMs } from "@/hooks/useNowMs"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { abbreviatePath, shortPath } from "@/lib/paths"
import { cn, compactElapsed, errorMessage } from "@/lib/utils"
import { focusThreadSearchHit, type ThreadSearchHit } from "./searchFocus"
import { ThreadTranscript } from "./ThreadTranscript"
import { PiStatusDot, piSessionRepository, piSessionWorktree, usePiRepositories } from "./usePiSidebar"

/** Widest a row's title and its details line get, one value so both edges line up. */
const ROW_TEXT_WIDTH = "max-w-[16rem]"
/** How many of the most recently used rows are read ahead, so their previews show at once. */
const PREFETCH_COUNT = 8
/** A preview is a picture: its file links open nothing. */
const NO_FILE_LINKS: FileLinks = { base: "", open: () => {} }

/** A row: a session, or one hit of a thread found by its content (`listed`: the thread's hits the search lists, `first` its first row, the one that names the thread). */
interface Entry { row: SessionRow; hit?: ThreadSearchHit; listed?: readonly ThreadSearchHit[]; first?: boolean }

const entryKey = ({ row, hit }: Entry) => (hit ? `${row.key}:${hit.itemId}:${hit.ordinal}` : row.key)

/** The preview transcript per row, the read for its version, kept until the row changes. */
const previews = new Map<string, { updatedAt: string; transcript: Promise<Transcript> }>()

/** The preview transcript of `row`, read once per version; a failed read is dropped so the next call retries. */
function loadPreview(row: SessionRow): Promise<Transcript> {
  const cached = previews.get(row.key)
  if (cached?.updatedAt === row.updatedAt) return cached.transcript
  const transcript = readSessionTranscript(row)
  previews.set(row.key, { updatedAt: row.updatedAt, transcript })
  transcript.catch(() => { if (previews.get(row.key)?.transcript === transcript) previews.delete(row.key) })
  return transcript
}

/** The stop of the project filter that lists archived sessions, which every other stop leaves out. */
const ARCHIVE_STOP = "Archive"

const isArchived = (row: SessionRow) => (row.kind === "thread" ? row.thread.archived : row.session.archived)

const isRunning = (row: SessionRow) => row.kind === "thread" && row.thread.status === "running"

/** Read the previews of the most recent `rows` (newest first) while the browser idles; a running thread's changes with every refresh. */
function prefetchPreviews(rows: readonly SessionRow[]): () => void {
  const read = () => rows.slice(0, PREFETCH_COUNT).forEach((row) => { if (!isRunning(row)) void loadPreview(row).catch(() => {}) })
  if (typeof requestIdleCallback === "undefined") {
    const timer = setTimeout(read, 0)
    return () => clearTimeout(timer)
  }
  const handle = requestIdleCallback(read)
  return () => cancelIdleCallback(handle)
}

/** The first row object seen per key and version: a list refresh builds new row objects, which must not count as a new row. */
const stableRows = new Map<string, SessionRow>()

function stableRow(row: SessionRow): SessionRow {
  const held = stableRows.get(row.key)
  if (held?.updatedAt === row.updatedAt) return held
  stableRows.set(row.key, row)
  return row
}

/** A picker preview of a row that need not be open: its transcript, shown like its tab; nothing attaches or streams. */
function SessionPreview({ row }: { row: SessionRow }) {
  const loaded = useLoaded(stableRow(row), loadPreview).value
  // A newer version of the same row keeps the last transcript on screen while it is read, so the reader's scroll stays
  const [held, setHeld] = useState<{ key: string; transcript: Transcript } | null>(null)
  if (loaded && held?.transcript !== loaded) setHeld({ key: row.key, transcript: loaded })
  // Empty while a row's first read runs or when it failed
  const transcript = loaded ?? (held?.key === row.key ? held.transcript : undefined)
  return <div className="flex h-full w-full flex-col overflow-hidden">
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
  const { rows: listed, error: listError } = useSessionRows()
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
  // The recent rows' previews are read ahead after load and whenever the list changes, so hovering shows them at once
  useEffect(() => (hostAccess ? prefetchPreviews(listed) : undefined), [hostAccess, listed])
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
      const thread = isArchived(row) ? await archiveSessionRow(row, false) : await threadOfRow(row)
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
  const error = actionError || search.error || listError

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
    renderPreview={(entry) => <SessionPreview row={entry.row} />}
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
