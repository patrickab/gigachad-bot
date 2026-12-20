// The phone's sessions list (`/m/sessions`): agent sessions and chats in one list, newest first, filtered by the server
// searches of both while a query is entered (`sessionEntries.ts`).
// - Agent rows stay live through the data layer's pushed thread list (`useSessionRows`); chats have no push, so they are
//   re-read whenever the app returns to the foreground
// - An importable session file opens by importing it first (`threadOfRow`), then its thread route
// - Every row is a 44 px touch target (`min-h-11`)
"use client"

import Link from "next/link"
import { useRouter } from "next/navigation"
import { useEffect, useState } from "react"
import { Search } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { sessionStatusMark, useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { useNowMs } from "@/hooks/useNowMs"
import { listAllChats, onForeground, threadOfRow, type ChatListing, type SessionRow, type SessionStatus } from "@/lib/client"
import { compactElapsed, errorMessage } from "@/lib/utils"
import { chatHref, threadHref } from "../routes"
import { matchedEntries, searchSessions, sessionEntries, type SessionEntry } from "./sessionEntries"

const ROW_CLASS = "flex min-h-11 w-full items-center gap-3 px-4 py-2 text-left active:bg-hover"

/** Every chat of the login, re-read on each return to the foreground; null until the first read. */
function useAllChats(): { chats: ChatListing[] | null; error: string } {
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
  return { chats, error }
}

function EntryText({ entry, status, nowMs }: { entry: SessionEntry; status?: SessionStatus; nowMs: number }) {
  const mark = status ? sessionStatusMark(status, nowMs) : null
  return <>
    <span className="flex min-w-0 flex-1 flex-col">
      <span data-row-title className="truncate text-sm text-ink">{entry.title}</span>
      <span className="truncate text-xs text-ink-faint">{entry.kind === "chat" ? "Chat" : "Agent"}{entry.place && ` · ${entry.place}`}</span>
    </span>
    <span className="flex shrink-0 flex-col items-end gap-0.5 text-xs text-ink-faint">
      {compactElapsed(Date.parse(entry.updatedAt), nowMs)}
      {mark && <span className="flex items-center gap-1 text-ink-subtle"><StatusDot tone={mark.tone} hollow={mark.hollow} />{mark.label}</span>}
    </span>
  </>
}

/** A session file not imported yet: a button that imports it, then opens its thread. */
function ImportableRow({ entry, row, nowMs, onError }: { entry: SessionEntry; row: SessionRow; nowMs: number; onError: (message: string) => void }) {
  const router = useRouter()
  const open = () => {
    threadOfRow(row).then(
      (thread) => router.push(threadHref(thread.threadId)),
      (cause: unknown) => onError(errorMessage(cause, "Could not open this session")),
    )
  }
  return <button type="button" onClick={open} className={ROW_CLASS}><EntryText entry={entry} nowMs={nowMs} /></button>
}

function EntryRow({ entry, status, nowMs, onError }: { entry: SessionEntry; status?: SessionStatus; nowMs: number; onError: (message: string) => void }) {
  if (entry.kind === "chat") {
    return <Link href={chatHref(entry.chat.historyFile)} className={ROW_CLASS}><EntryText entry={entry} nowMs={nowMs} /></Link>
  }
  const { row } = entry
  if (row.kind === "importable") return <ImportableRow entry={entry} row={row} nowMs={nowMs} onError={onError} />
  return <Link href={threadHref(row.thread.threadId)} className={ROW_CLASS}><EntryText entry={entry} status={status} nowMs={nowMs} /></Link>
}

function SearchField({ query, onChange }: { query: string; onChange: (query: string) => void }) {
  return <label className="sticky top-0 z-10 flex items-center gap-2 border-b border-divider bg-paper px-4">
    <Search className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
    {/* 16 px text: iOS zooms into smaller inputs on focus */}
    <input type="search" value={query} onChange={(event) => onChange(event.target.value)} aria-label="Search sessions" placeholder="Search"
      spellCheck={false} className="min-h-11 min-w-0 flex-1 bg-transparent text-base text-ink outline-none placeholder:text-ink-faint" />
  </label>
}

/** Agent sessions and chats, newest first, searchable across both. */
export function SessionList() {
  const { rows, loading, error: rowsError } = useSessionRows()
  const statuses = useSessionStatuses(rows)
  const { chats, error: chatsError } = useAllChats()
  const nowMs = useNowMs()
  const [query, setQuery] = useState("")
  const [openError, setOpenError] = useState("")
  const search = useDebouncedSearch(query.trim(), searchSessions)

  const isSearching = query.trim() !== ""
  const entries = isSearching ? matchedEntries(rows, search.hits ?? []) : sessionEntries(rows, chats ?? [])
  const isPending = isSearching ? search.hits === null : loading || chats === null
  const error = openError || search.error || rowsError || chatsError

  return <div className="flex flex-col">
    <SearchField query={query} onChange={setQuery} />
    <ErrorText className="px-4 py-2">{error}</ErrorText>
    <ul className="divide-y divide-divider">
      {entries.map((entry) => (
        <li key={entry.key}><EntryRow entry={entry} status={statuses.get(entry.key)} nowMs={nowMs} onError={setOpenError} /></li>
      ))}
    </ul>
    {isPending && <p className="px-4 py-3 text-sm text-ink-faint">{isSearching ? "Searching…" : "Loading…"}</p>}
    {!isPending && entries.length === 0 && <p className="px-4 py-3 text-sm text-ink-faint">{isSearching ? "No matches" : "No sessions yet"}</p>}
  </div>
}
