// The project dropdown of an empty chat's composer: picks the folder the first message starts a Pi thread in, and lists each
// folder's newest sessions (threads and importable session files, `features/threads/threadSessions`) to open on hover.
// - Opening a file's row imports it first; a failed open shows in the picker's header
"use client"

import { useCallback, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { Check, ChevronDown } from "lucide-react"
import { CommandPicker, type PickerGroup } from "@/components/ui/CommandPicker"
import { usePillPopover } from "@/components/ui/PillPopover"
import { useHostAccess } from "@/contexts/SettingsContext"
import { useLoadWhile } from "@/hooks/useLoadWhile"
import { threadOfRow, useSessionRows, type SessionRow } from "@/features/threads/threadSessions"
import type { ThreadSummary } from "@/features/threads/types"
import { fileRootTree, type PiRepository } from "@/lib/backend/api"
import { mountOf } from "@/lib/domain/files"
import { fuzzyPathScore, rankByScore } from "@/lib/fuzzy"
import { PATH_COLLATOR, baseName, isInside, trimSlash } from "@/lib/paths"
import { cn, compactElapsed, errorMessage } from "@/lib/utils"
import { piSessionRepository, piSessionsInside, usePiRepositories } from "./usePiSidebar"

/** A directory a Pi session can be asked to start in, with the newest session (thread or importable file) that ran in it or below it. */
export interface PiStartDirectory {
  path: string
  label: string
  latest: SessionRow | null
}

type Entry = { kind: "none" } | { kind: "unused"; count: number } | { kind: "folder"; directory: PiStartDirectory }

const NO_FOLDER_KEY = "none"
/** Sessions the side menu of a hovered row lists, newest first. */
const HOVER_SESSION_LIMIT = 8
/** Time the side menu stays after the pointer leaves, enough to cross the gap into it. */
const HOVER_CLOSE_MS = 150

function latestTime(directory: PiStartDirectory): number {
  return directory.latest ? Date.parse(directory.latest.updatedAt) : 0
}

/**
 * Directories a chat's first message can start a Pi session in: every checkout under `~/git` and every file mount, the most recently used first, the rest by name.
 *
 * - A checkout counts as used when a session ran in it, below it or in one of its worktrees, a mount when a session ran in it or below it
 */
export function piStartDirectories(repositories: readonly PiRepository[], mounts: readonly string[], sessions: readonly SessionRow[]): PiStartDirectory[] {
  const labels = new Map<string, string>()
  for (const mount of mounts) labels.set(trimSlash(mount), baseName(trimSlash(mount)))
  for (const repository of repositories) labels.set(trimSlash(repository.path), repository.name)
  const latest = new Map<string, SessionRow>()
  for (const session of sessions) {
    const repository = piSessionRepository(session, repositories)
    for (const path of labels.keys()) {
      if (!isInside(session.cwd, path) && trimSlash(repository?.path ?? "") !== path) continue
      const known = latest.get(path)
      if (!known || Date.parse(session.updatedAt) > Date.parse(known.updatedAt)) latest.set(path, session)
    }
  }
  return [...labels.entries()]
    .map(([path, label]) => ({ path, label, latest: latest.get(path) ?? null }))
    .sort((left, right) => latestTime(right) - latestTime(left) || PATH_COLLATOR.compare(left.label, right.label))
}

/**
 * Dropdown that picks the directory a chat's first message starts a Pi session in, `None` keeps a plain chat.
 *
 * - Lists the checkouts under `~/git` (`/api/pi/repos`) and the file mounts, the most recently used first by their coding sessions, searched with a fuzzy finder
 * - A row shows how long ago its newest session ran, hovering it lists its newest sessions beside the list, a click on one opens its thread (importing a file first)
 * - Picks any listed folder, the caller refuses one Pi cannot start in (a mount outside `~/git`)
 * - Hidden without host access, Pi needs it
 */
export function PiWorkspacePicker({ folder, onChange, onOpenThread }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenThread: (thread: ThreadSummary) => void
}) {
  const hostAccess = useHostAccess()
  const { rows: sessions, error } = useSessionRows()
  const [openError, setOpenError] = useState("")
  const repositories = usePiRepositories()
  const [mounts, setMounts] = useState<string[]>([])
  const [mountsFailed, setMountsFailed] = useState(false)
  const [query, setQuery] = useState("")
  const [showUnused, setShowUnused] = useState(false)
  // The row whose sessions the side menu lists, and its offset from the panel's top
  const [hovered, setHoveredRow] = useState<{ path: string; top: number } | null>(null)
  const closeTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const keepHover = () => clearTimeout(closeTimer.current)
  const leaveHover = () => {
    clearTimeout(closeTimer.current)
    closeTimer.current = setTimeout(() => setHoveredRow(null), HOVER_CLOSE_MS)
  }
  const popover = usePillPopover(useCallback(() => {
    setQuery("")
    setHoveredRow(null)
  }, []))
  const { open } = popover
  const setHovered = (path: string | null, row?: HTMLElement) => {
    keepHover()
    const panel = popover.panelRef.current
    if (path === null || !row || !panel) return setHoveredRow(null)
    const rowBox = (row.parentElement ?? row).getBoundingClientRect()
    setHoveredRow({ path, top: rowBox.top - panel.getBoundingClientRect().top })
  }
  // Rows age from the latest opening, set when its mount read settles
  const [now, setNow] = useState(Date.now)

  // Read on every opening, so a mount added meanwhile shows
  useLoadWhile(open, fileRootTree, ({ tree }) => {
    setMounts(tree.map(mountOf))
    setMountsFailed(false)
    setNow(Date.now())
  }, () => {
    setMountsFailed(true)
    setNow(Date.now())
  })

  if (!hostAccess) return null

  const trimmedQuery = query.trim()
  const searching = trimmedQuery.length > 0
  const directories = piStartDirectories(repositories, mounts, sessions)
  const folders = searching ? rankByScore(directories, (directory) => fuzzyPathScore(directory.path, trimmedQuery)) : directories
  // Never-used folders sit behind a chevron row, a search shows them all
  const used = searching ? folders : folders.filter((directory) => directory.latest)
  const unused = searching ? [] : folders.filter((directory) => !directory.latest)
  const asEntries = (list: PiStartDirectory[]): Entry[] => list.map((directory) => ({ kind: "folder", directory }))
  const groups: PickerGroup<Entry>[] = [
    { key: "none", items: searching ? [] : [{ kind: "none" }] },
    { key: "folders", label: searching ? undefined : "Projects", items: asEntries(used) },
    { key: "unused", items: unused.length === 0 ? [] : [{ kind: "unused", count: unused.length }, ...(showUnused ? asEntries(unused) : [])] },
  ]
  const name = folder === null ? null : baseName(folder)
  const sessionsOf = (path: string) => piSessionsInside(sessions, path, repositories)
    .slice(0, HOVER_SESSION_LIMIT)
  const panel = popover.panelRef.current
  const hoveredSessions = hovered && open ? sessionsOf(hovered.path) : []
  // Portaled into the panel, so a press on it counts as inside the popover; clicks stop here, the row under it in React would pick its folder
  const sideMenu = (label: string) => hovered && panel && hoveredSessions.length > 0 && createPortal(<div
    role="menu"
    aria-label={`Sessions in ${label}`}
    onMouseEnter={keepHover}
    onMouseLeave={leaveHover}
    onClick={(event) => event.stopPropagation()}
    onMouseDown={(event) => event.preventDefault()}
    style={{ top: hovered.top }}
    className="absolute left-full ml-2 flex w-64 flex-col rounded-2xl bg-surface p-1 shadow-[var(--shadow-md)]"
  >
    {hoveredSessions.map((session) => <button
      key={session.key}
      type="button"
      role="menuitem"
      onClick={() => {
        popover.close()
        setOpenError("")
        threadOfRow(session).then(onOpenThread, (cause: unknown) => setOpenError(errorMessage(cause, "Could not open this session")))
      }}
      className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-ink-muted transition-colors hover:bg-surface-elevated hover:text-ink focus-visible:bg-surface-elevated focus-visible:outline-none"
    >
      <span className="min-w-0 flex-1 truncate">{session.title}</span>
      <span className="shrink-0 text-[11px] tabular-nums text-ink-faint">{compactElapsed(Date.parse(session.updatedAt), now)}</span>
    </button>)}
  </div>, panel)
  return <CommandPicker<Entry>
    triggerLabel={`Project: ${name ?? "none"}`}
    triggerContent={<>
      <span className="max-w-32 truncate text-[13px]">{name ?? "None"}</span>
    </>}
    triggerClassName="h-8 px-2 text-ink-muted hover:bg-surface-elevated hover:text-ink"
    label="Project"
    placement="below"
    popover={popover}
    groups={groups}
    itemKey={(entry) => (entry.kind === "none" ? NO_FOLDER_KEY : entry.kind === "unused" ? "unused" : entry.directory.path)}
    searchPlaceholder="Search projects…"
    query={query}
    onQueryChange={setQuery}
    initialKey={folder ?? NO_FOLDER_KEY}
    header={mountsFailed ? "Could not list file mounts" : openError || (error ?? undefined)}
    emptyText="No projects"
    renderItem={(entry) => {
      if (entry.kind === "none") return <span onMouseEnter={() => setHovered(null)} className="flex min-w-0 flex-1 items-center gap-2">
        <span className="min-w-0 flex-1 truncate">None</span>
        {folder === null && <Check aria-hidden className="h-3.5 w-3.5 shrink-0 text-ink-muted" />}
      </span>
      if (entry.kind === "unused") return <span onMouseEnter={() => setHovered(null)} className="flex min-w-0 flex-1 items-center gap-2 text-ink-faint">
        <ChevronDown aria-hidden className={cn("h-3 w-3 shrink-0 transition-transform", showUnused && "rotate-180")} />
        <span aria-hidden className="text-[11px] tabular-nums">{entry.count}</span>
        <span className="sr-only">Not yet used</span>
      </span>
      const { path, label, latest } = entry.directory
      const age = latest && compactElapsed(Date.parse(latest.updatedAt), now)
      return <span onMouseEnter={(event) => setHovered(path, event.currentTarget)} onMouseLeave={leaveHover} className="flex min-w-0 flex-1 items-center gap-2">
        <span className="min-w-0 flex-1 truncate text-[13px] leading-5">{label}</span>
        {age && <span className="shrink-0 pl-1 text-[11px] tabular-nums text-ink-faint">{age}</span>}
        {path === folder && <Check aria-hidden className="h-3.5 w-3.5 shrink-0 text-ink-muted" />}
        {hovered?.path === path && sideMenu(label)}
      </span>
    }}
    onPick={(entry) => {
      if (entry.kind === "unused") {
        setShowUnused((shown) => !shown)
        return false
      }
      onChange(entry.kind === "none" ? null : entry.directory.path)
      return true
    }}
    panelClassName="w-72 overflow-visible rounded-2xl border-transparent bg-surface shadow-[var(--shadow-md)]"
  />
}
