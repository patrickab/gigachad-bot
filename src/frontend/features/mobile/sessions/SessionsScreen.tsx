// The phone's sessions list: agent sessions and chats, what waits and what runs first, then newest first, with a search and a
// project filter. Archived sessions show in search results only. The decisions agents ask for stand above the list.
// A login without host access sees its chats only, with no kind filter and no error about agent sessions.
"use client"

import Link from "next/link"
import { Fragment, useEffect, useState } from "react"
import { Bot, MessageCircle, MoreVertical, Server } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { useIsHostAccessDenied } from "@/contexts/SettingsContext"
import { inboxGroup } from "@/features/threads/inboxGroups"
import { usePiRepositoriesRead } from "@/features/threads/sessionCheckouts"
import { ServerAddressForm } from "@/features/settings/ServerAddress"
import { SessionDot } from "@/components/ui/SessionDot"
import { useWatchedStandings } from "@/features/threads/sessionStandings"
import { sessionStatusMark, useSessionRows } from "@/features/threads/threadSessions"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { useNowMs } from "@/hooks/useNowMs"
import { useResourceOnMount } from "@/hooks/useResource"
import { listAllChats, onChatChange, onForeground, projectsResource, syncCursorReady, type ChatListing, type SessionStatus } from "@/lib/client"
import { cancelInteraction, interactionPainted, startInteraction, type InteractionName } from "@/lib/perf"
import { platform } from "@/lib/platform"
import { cn, compactElapsed, errorMessage } from "@/lib/utils"
import { MobileScreen } from "../MobileScreen"
import { DesktopUiLink } from "../PhoneOffer"
import { chatHref, threadHref } from "../routes"
import { BottomSheet, EmptyNote, HeaderPicker, ICON_BUTTON, SearchField, SectionHeading, Segments, startSessionOpening, useShownSurface, type Choice } from "../ui"
import { ChatActions, SessionActions } from "./SessionActions"
import { entryProject, matchedEntries, searchSessions, sessionEntries, type SessionEntry } from "./sessionEntries"

const ROW_CLASS = "flex min-h-14 w-full items-center gap-3 px-4 py-2 text-left active:bg-hover"
const ABANDONED_BY_LIST: InteractionName[] = ["open_session", "return_session", "open_chat", "new_session", "send"]

/** Every chat of the login, null until read; read again after another device changed one and on each return to the foreground. */
function useAllChats(): { chats: ChatListing[] | null; error: string; dropChat: (historyFile: string) => void } {
  const [chats, setChats] = useState<ChatListing[] | null>(null)
  const [error, setError] = useState("")
  useEffect(() => {
    let controller = new AbortController()
    const read = () => {
      controller.abort()
      controller = new AbortController()
      const { signal } = controller
      syncCursorReady().then(() => listAllChats(signal)).then(
        (listed) => { setChats(listed); setError("") },
        (cause: unknown) => { if (!signal.aborted) setError(errorMessage(cause, "Could not load chats")) },
      )
    }
    read()
    const stops = [onForeground(read), onChatChange(read)]
    return () => {
      stops.forEach((stop) => stop())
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
      <span data-row-title className={cn("truncate text-sm text-ink", status?.unread && "font-semibold")}>{entry.title}</span>
      <span className="truncate text-xs text-ink-faint">{entry.place || (entry.kind === "chat" ? "Chat" : "Agent")}</span>
    </span>
    <span className="flex shrink-0 flex-col items-end gap-0.5 text-xs text-ink-faint">
      {compactElapsed(Date.parse(entry.updatedAt), nowMs)}
      {mark && <span className="flex items-center gap-1 text-ink-subtle"><SessionDot state={mark.state} />{mark.label}</span>}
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

function groupOf(entry: SessionEntry, status: SessionStatus | undefined, nowMs: number): string {
  const isPinned = entry.kind === "agent" && entry.row.pinned
  const sessionGroup = status && inboxGroup(status, isPinned)
  if (sessionGroup === "Needs you") return "Needs you"
  if (sessionGroup === "Running") return "Working"
  if (isPinned) return "Pinned"
  const dayStart = new Date(nowMs).setHours(0, 0, 0, 0)
  const at = Date.parse(entry.updatedAt)
  if (at >= dayStart) return "Today"
  return at >= dayStart - 6 * DAY_MS ? "This week" : "Earlier"
}
const DAY_MS = 86_400_000
const GROUPS = ["Needs you", "Working", "Pinned", "Today", "This week", "Earlier"]
const PAGE_SIZE = 60

function SessionSearch({ query, onChange }: { query: string; onChange: (query: string) => void }) {
  const change = (next: string) => {
    const needle = next.trim()
    if (!needle) cancelInteraction("search_sessions")
    else if (needle !== query.trim()) startInteraction("search_sessions")
    onChange(next)
  }
  return <SearchField label="Search sessions" placeholder="Search" query={query} onChange={change} className="sticky top-0 z-10 mx-3 mb-1" />
}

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
// Outlives opening a session and coming back, not a reload
let lastProject = ALL_PROJECTS

export function SessionsScreen() {
  const { rows, loading, error: rowsError } = useSessionRows()
  const { statusOf } = useWatchedStandings(rows)
  const { chats, error: chatsError, dropChat } = useAllChats()
  const { repositories, isSettled: areRepositoriesSettled } = usePiRepositoriesRead()
  const { value: knownProjects, error: projectsError } = useResourceOnMount(projectsResource)
  const nowMs = useNowMs()
  const isHostAccessDenied = useIsHostAccessDenied()
  const [query, setQuery] = useState("")
  const [filter, setFilter] = useState<EntryFilter>("all")
  const [picked, setPicked] = useState(lastProject)
  const [shownCount, setShownCount] = useState(PAGE_SIZE)
  const [menuEntry, setMenuEntry] = useState<SessionEntry | null>(null)
  const search = useDebouncedSearch(query.trim(), searchSessions)

  const statusOfEntry = (entry: SessionEntry) => entry.kind === "agent" ? statusOf(entry.row) : undefined
  const isSearching = query.trim() !== ""
  const listed = sessionEntries(rows.filter((row) => !row.thread.archived), chats ?? [], repositories)
  const projectOf = (entry: SessionEntry) => entryProject(entry, repositories, knownProjects ?? [])
  // Newest session first, as the list
  const projects = new Map(listed.flatMap((entry) => projectOf(entry) ?? []).map((choice) => [choice.value, choice]))
  const choices = [ALL_PROJECTS, ...projects.values()]
  const isListRead = !loading && chats !== null && areRepositoriesSettled && knownProjects !== undefined
  // A project whose last session is gone leaves the choices, and the list shows every project again
  const project = choices.find((choice) => choice.value === picked.value) ?? (isListRead ? ALL_PROJECTS : picked)
  const pickProject = (value: string) => {
    lastProject = choices.find((choice) => choice.value === value) ?? ALL_PROJECTS
    setPicked(lastProject)
  }
  const found = isSearching ? matchedEntries(rows, query.trim(), search.hits ?? [], repositories) : listed
  const isNarrowed = filter !== "all" || project !== ALL_PROJECTS
  const entries = found.filter((entry) => (filter === "all" || entry.kind === filter)
    && (project === ALL_PROJECTS || projectOf(entry)?.value === project.value))
  const grouped = GROUPS.map((name) => ({ name, entries: entries.filter((entry) => groupOf(entry, statusOfEntry(entry), nowMs) === name) }))
  const ordered = isSearching ? [{ name: "", entries }] : grouped.filter((group) => group.entries.length > 0)
  const shownKeys = new Set(ordered.flatMap((group) => group.entries).slice(0, shownCount).map((entry) => entry.key))
  const isPending = isSearching ? search.hits === null : loading || chats === null
  const agentsError = isHostAccessDenied ? null : rowsError
  const error = search.error || agentsError || chatsError || projectsError

  useEffect(() => { ABANDONED_BY_LIST.forEach(cancelInteraction) }, [])
  useShownSurface("sessions", { count: isPending ? undefined : entries.length, isReady: !isPending })
  const { hits } = search
  const hitCount = entries.length
  useEffect(() => {
    if (search.error) cancelInteraction("search_sessions")
    else if (hits) interactionPainted("search_sessions", "results", { count: hitCount })
  }, [hits, search.error, hitCount])

  return <MobileScreen title="Sessions" actions={<><DesktopUiLink />{platform.kind === "desktop" && <ServerButton />}<HeaderPicker label="Project" choices={choices} current={project} onChange={pickProject} /></>}><div className="flex flex-col pb-4">
    <SessionSearch query={query} onChange={setQuery} />
    {!isHostAccessDenied && <Segments label="Kinds" options={FILTERS} value={filter} onChange={setFilter} />}
    <ErrorText className="px-4 py-2">{error}</ErrorText>
    <ul>
      {ordered.map((group) => {
        const shown = group.entries.filter((entry) => shownKeys.has(entry.key))
        return shown.length > 0 && <Fragment key={group.name}>
          {group.name && <li role="presentation"><SectionHeading>{group.name}</SectionHeading></li>}
          {shown.map((entry) => <li key={entry.key}><EntryRow entry={entry} status={statusOfEntry(entry)} nowMs={nowMs} onMenu={setMenuEntry} /></li>)}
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
