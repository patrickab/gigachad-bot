// A searchable list of sessions that began elsewhere, for a document's chat to go on with one of them.
"use client"

import { useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { piSessionFolder, piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { isSessionNamed, useSessionRows } from "@/features/threads/threadSessions"
import type { SessionRow } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import { baseName } from "@/lib/paths"

/** More are found by typing. */
const MAX_OTHER_SESSIONS = 12

/** Sessions of the checkout that holds `path` first, then the newest others, without the `linked` ones the document has already. */
export function OtherSessions({ path, linked, onPick }: { path: string; linked: readonly ThreadSummary[]; onPick: (threadId: string) => void }) {
  const { rows, loading, error } = useSessionRows()
  const repositories = usePiRepositories()
  const [query, setQuery] = useState("")
  const checkout = piSessionRepository({ cwd: path }, repositories)
  const isOfCheckout = (row: SessionRow) => checkout !== undefined && piSessionRepository(row, repositories) === checkout
  const linkedIds = new Set(linked.map((thread) => thread.threadId))
  const found = rows.filter((row) => !row.thread.archived && !linkedIds.has(row.key) && isSessionNamed(row, query))
  const shown = [...found.filter(isOfCheckout), ...found.filter((row) => !isOfCheckout(row))].slice(0, MAX_OTHER_SESSIONS)
  return <section aria-label="Continue another session" className="mt-1 flex min-h-0 flex-col border-t border-divider pt-1">
    <input
      type="search"
      aria-label="Search other sessions"
      placeholder="Continue another session…"
      value={query}
      onChange={(event) => setQuery(event.target.value)}
      className="w-full rounded-xl bg-transparent px-2.5 py-1.5 text-ink outline-none placeholder:text-ink-faint"
    />
    <ul className="flex flex-col">
      {shown.map((row) => (
        <li key={row.key}>
          <button type="button" onClick={() => onPick(row.key)} className="flex w-full items-baseline gap-2 rounded-xl px-2.5 py-1.5 text-left text-ink-subtle transition-colors hover:bg-hover hover:text-ink">
            <span className="min-w-0 flex-1 truncate">{row.title}</span>
            <span className="max-w-24 shrink-0 truncate text-ink-faint">{baseName(piSessionFolder(row, repositories))}</span>
          </button>
        </li>
      ))}
      {shown.length === 0 && <li className="px-2.5 py-1.5 text-ink-faint">{loading ? "Loading…" : "No sessions"}</li>}
      {error && <li><ErrorText className="px-2.5 py-1">{error}</ErrorText></li>}
    </ul>
  </section>
}
