// The phone's sessions page against a fake backend at a phone viewport: agent sessions and chats merged newest first,
// running threads marked, server search filtering both, and every row leading to its route.
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import type { ThreadSummary } from "@/lib/domain/threads"
import type { ChatListing } from "@/lib/client"
import { chatHref, threadHref } from "@/features/mobile/routes"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { SessionList } from "@/features/mobile/sessions/SessionList"

const router = vi.hoisted(() => ({ push: vi.fn() }))

vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/m/sessions",
}))

const PHONE_WIDTH_PX = 390
const PHONE_HEIGHT_PX = 844

/** A socket that never opens: the lists are read over HTTP only. */
class SilentSocket {
  static OPEN = 1
  readyState = 0
  onopen = null
  onmessage = null
  onclose = null
  send() {}
  close() {}
}

function thread(threadId: string, updatedAt: string, extra: Partial<ThreadSummary> = {}): ThreadSummary {
  return {
    threadId, title: `Thread ${threadId}`, cwd: "/work/repo", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: updatedAt, updatedAt, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null, ...extra,
  }
}

function chat(historyFile: string, updatedAt: string, projectSlug: string | null = null): ChatListing {
  return { historyFile, projectSlug, title: `Chat ${historyFile}`, updatedAt }
}

const backend = {
  threads: [] as ThreadSummary[],
  chats: [] as ChatListing[],
  threadSearch: new Map<string, string[]>(),
  chatSearch: new Map<string, ChatListing[]>(),
}

function json(value: unknown): Response {
  return new Response(JSON.stringify(value), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const request = input instanceof Request ? input : new Request(new URL(String(input), "http://localhost"), init)
  const url = new URL(request.url)
  const query = url.searchParams.get("q") ?? ""
  if (url.pathname.endsWith("/threads/search")) {
    if (query.length < 2) return new Response(JSON.stringify({ detail: "A search query must be 2 to 200 characters" }), { status: 400 })
    return json((backend.threadSearch.get(query) ?? []).map((threadId) => ({ threadId, hits: [] })))
  }
  if (url.pathname.endsWith("/chat-histories/search")) {
    return json({ hits: (backend.chatSearch.get(query) ?? []).map((listing) => ({ ...listing, matches: [] })) })
  }
  if (url.pathname.endsWith("/threads")) return json(backend.threads)
  if (url.pathname.endsWith("/chat-histories/all")) return json({ chats: backend.chats })
  throw new Error(`Unexpected request ${url.pathname}`)
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", SilentSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
  Object.assign(window, { innerWidth: PHONE_WIDTH_PX, innerHeight: PHONE_HEIGHT_PX })
  window.dispatchEvent(new Event("resize"))
})

beforeEach(() => {
  backend.threads = [
    thread("older", "2026-01-01T00:00:00Z"),
    thread("busy", "2026-01-04T00:00:00Z", { status: "running" }),
  ]
  backend.chats = [chat("notes/c1.json", "2026-01-03T00:00:00Z"), chat("c2.json", "2025-12-31T00:00:00Z", "physics")]
})

afterEach(() => {
  backend.threadSearch.clear()
  backend.chatSearch.clear()
  router.push.mockReset()
})

/** The `/m/sessions` page as `app/m/sessions/page.tsx` renders it (features may not import `app/`). */
function MobileSessionsPage() {
  return <MobileScreen title="Sessions"><SessionList /></MobileScreen>
}

/** The row titles in list order, once `count` rows are shown. */
async function rowTitles(count: number): Promise<string[]> {
  const list = await screen.findByRole("list")
  await waitFor(() => expect(within(list).getAllByRole("listitem")).toHaveLength(count))
  return within(list).getAllByRole("listitem").map((item) => item.querySelector("[data-row-title]")?.textContent ?? "")
}

describe("mobile sessions list", () => {
  it("merges agent sessions and chats newest first and marks the running thread", async () => {
    render(<MobileSessionsPage />)
    expect(await rowTitles(4)).toEqual(["Thread busy", "Chat notes/c1.json", "Thread older", "Chat c2.json"])
    const busyRow = screen.getByRole("link", { name: /Thread busy/ })
    expect(within(busyRow).getByText("Running")).toBeInTheDocument()
    expect(screen.getAllByText("Running")).toHaveLength(1)
  })

  it("filters both kinds by the server search while text is entered", async () => {
    backend.threadSearch.set("needle", ["older"])
    backend.chatSearch.set("needle", [chat("c2.json", "2025-12-31T00:00:00Z", "physics")])
    render(<MobileSessionsPage />)
    await rowTitles(4)

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "needle" } })
    await waitFor(() => expect(screen.queryByText("Thread busy")).not.toBeInTheDocument())
    expect(await rowTitles(2)).toEqual(["Thread older", "Chat c2.json"])

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "" } })
    expect(await rowTitles(4)).toHaveLength(4)
  })

  it.each(["tax report", "ledger"])("finds a renamed session by its shown name or folder: %s", async (query) => {
    backend.threads = [...backend.threads, thread("renamed", "2026-01-02T00:00:00Z", { title: "Tax report", cwd: "/work/ledger" })]
    render(<MobileSessionsPage />)
    await rowTitles(5)

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: query } })
    await waitFor(() => expect(screen.queryByText("Thread busy")).not.toBeInTheDocument())
    expect(await rowTitles(1)).toEqual(["Tax report"])
  })

  it("shows chat hits and no error for one typed letter", async () => {
    backend.chatSearch.set("z", [chat("c2.json", "2025-12-31T00:00:00Z", "physics")])
    render(<MobileSessionsPage />)
    await rowTitles(4)

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "z" } })
    await waitFor(() => expect(screen.queryByText("Searching…")).not.toBeInTheDocument())
    expect(await rowTitles(1)).toEqual(["Chat c2.json"])
    expect(screen.queryByText(/2 to 200 characters/)).not.toBeInTheDocument()
  })

  it("leaves an archived session out of the list and finds it by search", async () => {
    backend.threads = [...backend.threads, thread("gone", "2026-01-05T00:00:00Z", { archived: true })]
    render(<MobileSessionsPage />)
    expect(await rowTitles(4)).not.toContain("Thread gone")

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "gone" } })
    await waitFor(() => expect(screen.queryByText("Thread busy")).not.toBeInTheDocument())
    expect(await rowTitles(1)).toEqual(["Thread gone"])
  })

  it("links thread rows to the thread route and chat rows to the chat route", async () => {
    render(<MobileSessionsPage />)
    await rowTitles(4)
    expect(screen.getByRole("link", { name: /Thread busy/ })).toHaveAttribute("href", threadHref("busy"))
    expect(screen.getByRole("link", { name: /Chat notes\/c1\.json/ })).toHaveAttribute("href", chatHref("notes/c1.json"))
    expect(screen.getByRole("link", { name: /Chat c2\.json/ })).toHaveAttribute("href", chatHref("c2.json"))
  })
})
