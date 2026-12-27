// The phone's sessions list (`/m/sessions`): agent sessions and chats in one list, what waits and
// what runs first, then newest first, filtered by a search of
// both while a query is entered (`sessionEntries.ts`).
// - Archived sessions show in search results only, where their menu restores them
// - The header's picker narrows the list to one project. The pick outlives opening a session and coming back, not a reload:
//   the list starts with every project
// - Agent rows stay live through the data layer's pushed thread list (`useSessionRows`); chats have no push, so they are
//   re-read whenever the app returns to the foreground
// - In the app the header also changes the server address
// - Decisions that agents ask for stand above the list (`OpenAsks`); a row's menu holds the session's actions
// - For the performance records a row's tap starts the opening, and arriving here gives up what never ended
"use client"

import Link from "next/link"
import { Fragment, useEffect, useState } from "react"
import { Bot, MessageCircle, MoreVertical, Search, Server } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { usePiRepositoriesRead } from "@/features/threads/sessionCheckouts"
import { ServerAddressForm } from "@/features/settings/ServerAddress"
import { sessionStatusMark, useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { useNowMs } from "@/hooks/useNowMs"
import { listAllChats, onForeground, type ChatListing, type SessionStatus } from "@/lib/client"
import { cancelInteraction, interactionPainted, startInteraction, type InteractionName } from "@/lib/perf"
import { platform } from "@/lib/platform"
import { cn, compactElapsed, errorMessage } from "@/lib/utils"
import { MobileScreen } from "../MobileScreen"
import { chatHref, threadHref } from "../routes"
import { BottomSheet, EmptyNote, HeaderPicker, ICON_BUTTON, SectionHeading, Segments, startSessionOpening, useShownSurface, type Choice } from "../ui"
import { OpenAsks } from "./OpenAsks"
import { ChatActions, SessionActions } from "./SessionActions"
import { entryProject, matchedEntries, searchSessions, sessionEntries, type SessionEntry } from "./sessionEntries"

const ROW_CLASS = "flex min-h-14 w-full items-center gap-3 px-4 py-2 text-left active:bg-hover"
/** What waits for a session or chat view, which the list has left. */
const ABANDONED_BY_LIST: InteractionName[] = ["open_session", "return_session", "open_chat", "new_session", "send"]

/** Every chat of the login, re-read on each return to the foreground; null until the first read. */
function useAllChats(): { chats: ChatListing[] | null; error: string; dropChat: (historyFile: string) => void } {
  const [chats, setChats] = useState<ChatListing[] | null>(null)
  const [error, setError] = useState("")
  useEffect(() => {
    let controller = new AbortController()
    const read = () => {
      controller.abort()
      controller = new AbortController()
      const { signal } = controller
      listAllChats(signal).then(
        (listed) => { setChats(listed); setError("") },
        (cause: unknown) => { if (!signal.aborted) setError(errorMessage(cause, "Could not load chats")) },
      )
    }
    read()
    const stopForeground = onForeground(read)
    return () => {
      stopForeground()
      controller.abort()
    }
  }, [])
  const dropChat = (historyFile: string) => setChats((current) => current?.filter((chat) => chat.historyFile !== historyFile) ?? null)
  return { chats, error, dropChat }
}

function EntryText({ entry, status, nowMs }: { entry: SessionEntry; status?: SessionStatus; nowMs: number }) {
  const mark = status ? sessionStatusMark(status, nowMs) : null
  return <>
    <span className="flex min-w-0 flex-1 flex-col">
      <span data-row-title className="truncate text-sm text-ink">{entry.title}</span>
      <span className="truncate text-xs text-ink-faint">{entry.place || (entry.kind === "chat" ? "Chat" : "Agent")}</span>
    </span>
    <span className="flex shrink-0 flex-col items-end gap-0.5 text-xs text-ink-faint">
      {compactElapsed(Date.parse(entry.updatedAt), nowMs)}
      {mark && <span className="flex items-center gap-1 text-ink-subtle"><StatusDot tone={mark.tone} hollow={mark.hollow} large={entry.kind !== "chat" && entry.row.thread.isSupervisor} />{mark.label}</span>}
    </span>
  </>
}

function EntryRow({ entry, status, nowMs, onMenu }: { entry: SessionEntry; status?: SessionStatus; nowMs: number; onMenu: (entry: SessionEntry) => void }) {
  const isChat = entry.kind === "chat"
  const Icon = isChat ? MessageCircle : Bot
  const startOpening = () => {
    if (isChat) startInteraction("open_chat", { key: entry.chat.historyFile })
    else startSessionOpening(entry.row.thread.threadId)
  }
  return <div className="flex items-center">
    <Link href={isChat ? chatHref(entry.chat.historyFile) : threadHref(entry.row.thread.threadId)} onClick={startOpening} className={cn(ROW_CLASS, "min-w-0 flex-1 pr-1")}>
      <Icon className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
      <EntryText entry={entry} status={status} nowMs={nowMs} />
    </Link>
    <button type="button" aria-label={`Actions of ${entry.title}`} onClick={() => onMenu(entry)} className={ICON_BUTTON}><MoreVertical className="h-4 w-4" aria-hidden="true" /></button>
  </div>
}

type EntryFilter = "all" | "agent" | "chat"
const FILTERS: { value: EntryFilter; label: string }[] = [{ value: "all", label: "All" }, { value: "agent", label: "Agents" }, { value: "chat", label: "Chats" }]

/** The heading an entry sorts under: what waits for the user and what works come before the rest. */
function groupOf(entry: SessionEntry, status: SessionStatus | undefined, nowMs: number): string {
  if (status?.waiting) return "Needs you"
  if (status?.running) return "Working"
  if (entry.kind === "agent" && entry.row.pinned) return "Pinned"
  const dayStart = new Date(nowMs).setHours(0, 0, 0, 0)
  const at = Date.parse(entry.updatedAt)
  if (at >= dayStart) return "Today"
  return at >= dayStart - 6 * DAY_MS ? "This week" : "Earlier"
}
const DAY_MS = 86_400_000
const GROUPS = ["Needs you", "Working", "Pinned", "Today", "This week", "Earlier"]
/** Entries rendered at first and per "Show more". */
const PAGE_SIZE = 60

function SearchField({ query, onChange }: { query: string; onChange: (query: string) => void }) {
  const change = (next: string) => {
    const needle = next.trim()
    if (!needle) cancelInteraction("search_sessions")
    else if (needle !== query.trim()) startInteraction("search_sessions")
    onChange(next)
  }
  return <label className="sticky top-0 z-10 mx-3 mb-1 flex items-center gap-2 rounded-full border border-divider bg-surface px-4">
    <Search className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
    {/* 16 px text: iOS zooms into smaller inputs on focus */}
    <input type="search" value={query} onChange={(event) => change(event.target.value)} aria-label="Search sessions" placeholder="Search"
      spellCheck={false} className="min-h-11 min-w-0 flex-1 bg-transparent text-base text-ink outline-none [&::-webkit-search-cancel-button]:hidden placeholder:text-ink-faint" />
  </label>
}

/** The app's server address, to change it. */
function ServerButton() {
  const [isOpen, setOpen] = useState(false)
  return <>
    <button type="button" aria-label="Server address" onClick={() => setOpen(true)} className={ICON_BUTTON}><Server className="h-5 w-5" aria-hidden="true" /></button>
    <BottomSheet title="Server address" isOpen={isOpen} onClose={() => setOpen(false)}>
      <div className="px-4 pb-4"><ServerAddressForm initialAddress={platform.serverOrigin() ?? ""} /></div>
    </BottomSheet>
  </>
}

const ALL_PROJECTS: Choice = { value: "", label: "All projects" }
let lastProject = ALL_PROJECTS

/** Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and project. */
export function SessionsScreen() {
  const { rows, loading, error: rowsError } = useSessionRows()
  const statuses = useSessionStatuses(rows)
  const { chats, error: chatsError, dropChat } = useAllChats()
  const { repositories, isSettled: areRepositoriesSettled } = usePiRepositoriesRead()
  const nowMs = useNowMs()
  const [query, setQuery] = useState("")
  const [filter, setFilter] = useState<EntryFilter>("all")
  const [picked, setPicked] = useState(lastProject)
  const [shownCount, setShownCount] = useState(PAGE_SIZE)
  const [menuEntry, setMenuEntry] = useState<SessionEntry | null>(null)
  const search = useDebouncedSearch(query.trim(), searchSessions)

  const isSearching = query.trim() !== ""
  const listed = sessionEntries(rows.filter((row) => !row.thread.archived), chats ?? [], repositories)
  // Newest session first, as the list
  const projects = new Map(listed.flatMap((entry) => entryProject(entry, repositories) ?? []).map((choice) => [choice.value, choice]))
  const choices = [ALL_PROJECTS, ...projects.values()]
  const isListRead = !loading && chats !== null && areRepositoriesSettled
  // A project whose last session is gone leaves the choices, and the list shows every project again
  const project = choices.find((choice) => choice.value === picked.value) ?? (isListRead ? ALL_PROJECTS : picked)
  const pickProject = (value: string) => {
    lastProject = choices.find((choice) => choice.value === value) ?? ALL_PROJECTS
    setPicked(lastProject)
  }
  const found = isSearching ? matchedEntries(rows, query.trim(), search.hits ?? [], repositories) : listed
  const isNarrowed = filter !== "all" || project !== ALL_PROJECTS
  const entries = found.filter((entry) => (filter === "all" || entry.kind === filter)
    && (project === ALL_PROJECTS || entryProject(entry, repositories)?.value === project.value))
  const grouped = GROUPS.map((name) => ({ name, entries: entries.filter((entry) => groupOf(entry, statuses.get(entry.key), nowMs) === name) }))
  const ordered = isSearching ? [{ name: "", entries }] : grouped.filter((group) => group.entries.length > 0)
  const shownKeys = new Set(ordered.flatMap((group) => group.entries).slice(0, shownCount).map((entry) => entry.key))
  const isPending = isSearching ? search.hits === null : loading || chats === null
  const error = search.error || rowsError || chatsError

  useEffect(() => { ABANDONED_BY_LIST.forEach(cancelInteraction) }, [])
  useShownSurface("sessions", { count: isPending ? undefined : entries.length, isReady: !isPending })
  const { hits } = search
  const hitCount = entries.length
  useEffect(() => {
    if (search.error) cancelInteraction("search_sessions")
    else if (hits) interactionPainted("search_sessions", "results", { count: hitCount })
  }, [hits, search.error, hitCount])

  return <MobileScreen title="Sessions" actions={<>{platform.kind === "desktop" && <ServerButton />}<HeaderPicker label="Project" choices={choices} current={project} onChange={pickProject} /></>}><div className="flex flex-col pb-4">
    <SearchField query={query} onChange={setQuery} />
    <Segments label="Kinds" options={FILTERS} value={filter} onChange={setFilter} />
    <OpenAsks />
    <ErrorText className="px-4 py-2">{error}</ErrorText>
    <ul>
      {ordered.map((group) => {
        const shown = group.entries.filter((entry) => shownKeys.has(entry.key))
        return shown.length > 0 && <Fragment key={group.name}>
          {group.name && <li role="presentation"><SectionHeading>{group.name}</SectionHeading></li>}
          {shown.map((entry) => <li key={entry.key}><EntryRow entry={entry} status={statuses.get(entry.key)} nowMs={nowMs} onMenu={setMenuEntry} /></li>)}
        </Fragment>
      })}
    </ul>
    {entries.length > shownCount && <button type="button" onClick={() => setShownCount((count) => count + PAGE_SIZE)} className="min-h-11 text-sm text-ink-subtle active:bg-hover">Show more</button>}
    {isPending && <p className="px-4 py-3 text-sm text-ink-faint">{isSearching ? "Searching…" : "Loading…"}</p>}
    {!isPending && entries.length === 0 && <EmptyNote>{isSearching || isNarrowed ? "No matches" : "No sessions yet"}</EmptyNote>}
    <BottomSheet title={menuEntry?.title ?? ""} isOpen={menuEntry !== null} onClose={() => setMenuEntry(null)}>
      {menuEntry?.kind === "agent" && <SessionActions row={menuEntry.row} onDone={() => setMenuEntry(null)} />}
      {menuEntry?.kind === "chat" && <ChatActions historyFile={menuEntry.chat.historyFile} onGone={() => { dropChat(menuEntry.chat.historyFile); setMenuEntry(null) }} />}
    </BottomSheet>
  </div></MobileScreen>
}
