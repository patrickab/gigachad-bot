// The Alt+A panel over every agent session: find one by name or content, preview, open, pin, archive or delete it.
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
import { isSessionNamed, useSessionRows } from "@/features/threads/threadSessions"
import {
  archiveSessionRow, pinSessionRow, readSessionTranscript, searchSessionThreads,
  type PiRepository, type SessionRow, type SessionStatus, type Transcript,
} from "@/lib/client"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { useEventListener } from "@/hooks/useEventListener"
import { useNowMs } from "@/hooks/useNowMs"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { shortPath } from "@/lib/paths"
import { cn, errorMessage, isModKey, isKeyOwnedByTarget } from "@/lib/utils"
import { focusThreadSearchHit, type ThreadSearchHit } from "./searchFocus"
import { ThreadTranscript } from "./ThreadTranscript"
import { useFollowedStandings } from "@/features/threads/sessionStandings"
import { useSupervisedWorkReads } from "@/features/threads/useSupervisedWork"
import { PiStatusDot, useSessionDelete } from "./usePiSidebar"

// Longer than a held arrow key takes per row, so a row passed by requests nothing
const PREVIEW_REST_MS = 50
// A preview is a picture: its file links open nothing
const NO_FILE_LINKS: FileLinks = { base: "", open: () => {} }

/** A session, or one content hit of it: `listed` are the thread's hits, the `first` one's row names the thread. */
interface Entry { row: SessionRow; hit?: ThreadSearchHit; listed?: readonly ThreadSearchHit[]; first?: boolean }

const entryKey = ({ row, hit }: Entry) => (hit ? `${row.key}:${hit.itemId}:${hit.ordinal}` : row.key)

// A page of a transcript can be large
const MAX_CACHED_PREVIEWS = 10

interface Preview { updatedAt: string; transcript: Transcript }

/** By row key, the least recently used first. */
const previews = new Map<string, Preview>()

function cachePreview(key: string, preview: Preview) {
  previews.delete(key)
  previews.set(key, preview)
  if (previews.size > MAX_CACHED_PREVIEWS) previews.delete(previews.keys().next().value!)
}

const ARCHIVE_STOP = "Archive"

const isArchived = (row: SessionRow) => row.thread.archived

// The app takes Ctrl+P (Cmd+P) from the browser's print dialog
const isPinKey = (event: { key: string; ctrlKey: boolean; metaKey: boolean; altKey: boolean; shiftKey: boolean }) =>
  isModKey(event) && !event.altKey && !event.shiftKey && event.key.toLowerCase() === "p"

type RowAction = "archive" | "restore" | "delete"

/**
 * Read the previews of `wanted`, at once when the picker opens and later once it rests, and abort the reads of other rows.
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

/** The transcript of a row that need not be open; nothing attaches or streams. */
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

function SessionRowView({ entry: { row, hit, first = true }, status, repositories, now }: { entry: Entry; status: SessionStatus; repositories: readonly PiRepository[]; now: number }) {
  if (hit && !first) {
    return <span className={cn("ml-5 truncate py-0.5 text-[10px] text-ink-subtle", SESSION_TEXT_WIDTH)}>{snippetText(hit)}</span>
  }
  return <SessionCard title={row.title} mark={<PiStatusDot status={status} isSupervisor={row.thread.isSupervisor} />} isUnread={status.unread} at={Date.parse(row.updatedAt)} now={now}
    snippet={hit && snippetText(hit)}
    place={<>
      {row.pinned && <Pin role="img" aria-label="Pinned" className="h-3 w-3 shrink-0 self-center" />}
      <span className="min-w-0 truncate">{piSessionPlace(row, repositories)}</span>
    </>} />
}

/**
 * The sessions most recently used first, the front tab's highlighted, filtered by project with Tab and by name or content when typing.
 *
 * - Ctrl+P pins the highlighted row, with the panel closed the front tab's thread
 * - Delete arms a row: Delete again deletes it, `a` archives it, any other key disarms
 * - Picking an archived session restores it
 */
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void }) {
  const hostAccess = useHostAccess()
  const { rows: listed, loading: isListLoading, error: listError, retry: retryList } = useSessionRows()
  const { open, show, close } = useAltKeyPicker("a", hostAccess)
  const { statusOf } = useFollowedStandings(listed)
  // The closed picker stays mounted: only the open one reads the factory
  useSupervisedWorkReads(open ? listed.filter((row) => !isArchived(row)) : [])
  const repositories = usePiRepositories()
  const now = useNowMs()
  const { tab, dropItem } = useTab()
  const [query, setQuery] = useState("")
  // Rows hidden while their archive, restore or delete runs
  const [changing, setChanging] = useState<ReadonlySet<string>>(() => new Set())
  // The row Delete armed: the next Delete or `a` acts on it, only while it is still the highlighted one
  const [armed, setArmed] = useState<string | null>(null)
  const [actionError, setActionError] = useState("")
  const search = useDebouncedSearch(query.trim(), searchSessionThreads)
  const projectOf = (row: SessionRow) => piSessionRepository(row, repositories)?.name ?? shortPath(row.cwd)
  // By last use, as the list is newest first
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
  const deleteSession = useSessionDelete()
  // Includes the check for unmerged work: pressing the keys again starts no second removal
  const removing = useRef(new Set<string>())
  const tabActive = useTabActive()
  // The open panel handles the key itself, for its highlighted row; in another picker or a modal it means nothing
  useEventListener("window", "keydown", (event) => {
    if (!isPinKey(event) || isKeyOwnedByTarget(event) || (event.target instanceof Element && event.target.closest('[data-floating-picker], [aria-modal="true"]'))) return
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
      if (action === "delete") await deleteSession(row)
      else await archiveSessionRow(row, action === "archive")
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
      // The front tab showing the archived thread falls back to the start page, as it does after a delete
      if (action === "archive" && piThreadOf(tab) === row.key) dropItem()
    } catch (cause) {
      setActionError(errorMessage(cause, `Could not ${action} this session`))
    } finally {
      removing.current.delete(row.key)
    }
  }
  const openRow = async (row: SessionRow) => {
    setActionError("")
    try {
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
    renderItem={(entry) => <SessionRowView entry={entry} status={statusOf(entry.row)} repositories={repositories} now={now} />}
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
