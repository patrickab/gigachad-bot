// The phone's sessions page against a fake backend at a phone viewport.
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { stubFakeSocket } from "@/__tests__/fakeSocket"
import { openWorkspace, threadSummary } from "@/__tests__/threadFixtures"
import type { ThreadSummary, ThreadWorkspace } from "@/lib/domain/threads"
import type { ChatListing } from "@/lib/client"
import { chatDraftKey } from "@/features/mobile/chat/newChat"
import { forgetDraft, readDraft, threadDraftKey, updateDraft } from "@/features/mobile/drafts"
import { chatHref, threadHref } from "@/features/mobile/routes"
import { SessionsScreen } from "@/features/mobile/sessions/SessionsScreen"

const router = vi.hoisted(() => ({ push: vi.fn() }))

const { announceChatWrite, changeFeed } = await vi.hoisted(() => import("@/__tests__/fakeChangeFeed"))
vi.mock("@/lib/client/streams/changes", changeFeed)

vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/m/sessions",
}))

const PHONE_WIDTH_PX = 390
const PHONE_HEIGHT_PX = 844

function thread(threadId: string, updatedAt: string, extra: Partial<ThreadSummary> = {}): ThreadSummary {
  return threadSummary(threadId, { title: `Thread ${threadId}`, cwd: "/work/repo", createdAt: updatedAt, updatedAt, ...extra })
}

function chat(historyFile: string, updatedAt: string, projectSlug: string | null = null): ChatListing {
  return { historyFile, projectSlug, title: `Chat ${historyFile}`, updatedAt }
}

const backend = {
  threads: [] as ThreadSummary[],
  repositories: ["pde_frog", "other"].map((name) => ({ name, path: `/git/${name}`, worktrees_path: `/git/worktrees/${name}` })),
  chats: [] as ChatListing[],
  projects: [] as { slug: string; name: string; archived: boolean; folder: string | null }[],
  threadSearch: new Map<string, string[]>(),
  chatSearch: new Map<string, ChatListing[]>(),
  unmerged: [] as string[],
  workspaces: {} as Record<string, ThreadWorkspace>,
  workspaceReads: [] as string[],
  waves: [] as object[],
  archived: [] as string[],
  failsDelete: false,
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
  if (url.pathname.endsWith("/api/projects")) return json({ projects: backend.projects })
  if (url.pathname.endsWith("/pi/repos")) return json(backend.repositories)
  if (url.pathname.endsWith("/threads/unmerged")) return json(backend.unmerged)
  if (url.pathname.endsWith("/workspace")) {
    const threadId = url.pathname.split("/").at(-2)!
    backend.workspaceReads.push(threadId)
    return json({ workspace: backend.workspaces[threadId] ?? null, preview: null })
  }
  if (url.pathname.endsWith("/factory/read")) return json({ version: 1, waveRows: backend.waves })
  if (url.pathname.endsWith("/archive")) {
    backend.archived.push(url.pathname.split("/").at(-2)!)
    return new Response(null, { status: 204 })
  }
  if (request.method === "DELETE") {
    if (backend.failsDelete) return new Response(JSON.stringify({ detail: "Engine unavailable" }), { status: 503 })
    if (url.pathname.includes("/chat-histories/cascade/")) return json({ deleted: ["notes/c1.json", "notes/branch.json"] })
    backend.threads = backend.threads.filter(({ threadId }) => threadId !== url.pathname.split("/").at(-1))
    return new Response(null, { status: 204 })
  }
  if (url.pathname.endsWith("/threads")) return json(backend.threads)
  if (url.pathname.endsWith("/chat-histories/all")) return json({ chats: backend.chats })
  throw new Error(`Unexpected request ${url.pathname}`)
}

beforeAll(() => {
  // Its sockets never open: the lists are read over HTTP only
  stubFakeSocket()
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
  backend.projects = []
})

afterEach(() => {
  backend.threadSearch.clear()
  backend.chatSearch.clear()
  backend.unmerged = []
  backend.workspaces = {}
  backend.workspaceReads = []
  backend.waves = []
  backend.archived = []
  backend.failsDelete = false
  router.push.mockReset()
})

async function rowTitles(count: number): Promise<string[]> {
  const list = await screen.findByRole("list")
  await waitFor(() => expect(within(list).getAllByRole("listitem")).toHaveLength(count))
  return within(list).getAllByRole("listitem").map((item) => item.querySelector("[data-row-title]")?.textContent ?? "")
}

describe("mobile sessions list", () => {
  it("merges agent sessions and chats newest first and marks the running thread", async () => {
    render(<SessionsScreen />)
    expect(await rowTitles(4)).toEqual(["Thread busy", "Chat notes/c1.json", "Thread older", "Chat c2.json"])
    const busyRow = screen.getByRole("link", { name: /Thread busy/ })
    expect(within(busyRow).getByText("Running")).toBeInTheDocument()
    expect(screen.getAllByText("Running")).toHaveLength(1)
  })

  it("shows a chat another device started while the list is open", async () => {
    render(<SessionsScreen />)
    await rowTitles(4)
    backend.chats = [chat("c3.json", "2026-01-05T00:00:00Z"), ...backend.chats]
    act(() => announceChatWrite("c3.json"))
    expect(await rowTitles(5)).toContain("Chat c3.json")
  })

  it("groups sessions by their merges and waves, and reads the workspaces of unmerged work only", async () => {
    backend.threads = [
      thread("idle", "2026-01-06T00:00:00Z"), thread("lead", "2026-01-05T00:00:00Z", { isSupervisor: true }),
      thread("landing", "2026-01-04T00:00:00Z"), thread("stuck", "2026-01-03T00:00:00Z"),
    ]
    backend.chats = []
    backend.unmerged = ["landing", "stuck"]
    backend.workspaces = {
      landing: openWorkspace({ state: "landing" }),
      stuck: openWorkspace({ last_land: { ok: false, commit: null, reason: "gates", detail: null } }),
    }
    backend.waves = [{
      id: "wave", tag: "plan/wave", repo: "/work/repo", title: "wave", stage: "building", reason: null, running: true, interrupted: false, attention: false,
      createdAt: "2026-01-05T00:00:00Z", usage: null, endedAt: null, counts: { done: 0, total: 1 }, origin: "lead", tasks: [],
    }]
    render(<SessionsScreen />)
    await screen.findByText("Merge failed")
    await screen.findByText("Merging")
    await screen.findByText("Running waves")
    expect(screen.getAllByRole("heading").map((heading) => heading.textContent)).toEqual(expect.arrayContaining(["Needs you", "Working"]))
    expect(await rowTitles(4)).toEqual(["Thread stuck", "Thread lead", "Thread landing", "Thread idle"])
    expect(backend.workspaceReads.sort()).toEqual(["landing", "stuck"])
  })

  it("filters both kinds by the server search while text is entered", async () => {
    backend.threadSearch.set("needle", ["older"])
    backend.chatSearch.set("needle", [chat("c2.json", "2025-12-31T00:00:00Z", "physics")])
    render(<SessionsScreen />)
    await rowTitles(4)

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "needle" } })
    await waitFor(() => expect(screen.queryByText("Thread busy")).not.toBeInTheDocument())
    expect(await rowTitles(2)).toEqual(["Thread older", "Chat c2.json"])

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "" } })
    expect(await rowTitles(4)).toHaveLength(4)
  })

  it.each(["tax report", "ledger"])("finds a renamed session by its shown name or folder: %s", async (query) => {
    backend.threads = [...backend.threads, thread("renamed", "2026-01-02T00:00:00Z", { title: "Tax report", cwd: "/work/ledger" })]
    render(<SessionsScreen />)
    await rowTitles(5)

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: query } })
    await waitFor(() => expect(screen.queryByText("Thread busy")).not.toBeInTheDocument())
    expect(await rowTitles(1)).toEqual(["Tax report"])
  })

  it("shows chat hits and no error for one typed letter", async () => {
    backend.chatSearch.set("z", [chat("c2.json", "2025-12-31T00:00:00Z", "physics")])
    render(<SessionsScreen />)
    await rowTitles(4)

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "z" } })
    await waitFor(() => expect(screen.queryByText("Searching…")).not.toBeInTheDocument())
    expect(await rowTitles(1)).toEqual(["Chat c2.json"])
    expect(screen.queryByText(/2 to 200 characters/)).not.toBeInTheDocument()
  })

  it("leaves an archived session out of the list and finds it by search", async () => {
    backend.threads = [...backend.threads, thread("gone", "2026-01-05T00:00:00Z", { archived: true })]
    render(<SessionsScreen />)
    expect(await rowTitles(4)).not.toContain("Thread gone")

    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "gone" } })
    await waitFor(() => expect(screen.queryByText("Thread busy")).not.toBeInTheDocument())
    expect(await rowTitles(1)).toEqual(["Thread gone"])
  })

  it("asks in the sheet before it archives a session with unmerged work, and archives others at once", async () => {
    backend.unmerged = ["older"]
    render(<SessionsScreen />)
    await rowTitles(4)

    fireEvent.click(screen.getByRole("button", { name: "Actions of Thread older" }))
    fireEvent.click(await screen.findByRole("button", { name: "Archive" }))
    await screen.findByText(/has unmerged changes/)
    fireEvent.click(screen.getByRole("button", { name: "Keep it" }))
    expect(backend.archived).toEqual([])
    fireEvent.click(await screen.findByRole("button", { name: "Archive" }))
    fireEvent.click(await screen.findByRole("button", { name: "Yes, archive this session" }))
    await waitFor(() => expect(backend.archived).toEqual(["older"]))

    fireEvent.click(await screen.findByRole("button", { name: "Actions of Thread busy" }))
    fireEvent.click(await screen.findByRole("button", { name: "Archive" }))
    await waitFor(() => expect(backend.archived).toEqual(["older", "busy"]))
  })

  it("names unmerged work when it asks to delete a session", async () => {
    backend.unmerged = ["older"]
    render(<SessionsScreen />)
    await rowTitles(4)

    fireEvent.click(screen.getByRole("button", { name: "Actions of Thread older" }))
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }))
    expect(await screen.findByRole("button", { name: "Yes, delete this session" })).toBeInTheDocument()
    expect(screen.getByText(/has unmerged changes.*cannot be restored/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Keep it" }))
    expect(await screen.findByRole("button", { name: "Archive" })).toBeInTheDocument()
    expect(screen.queryByText(/has unmerged changes/)).not.toBeInTheDocument()
  })

  it("forgets the draft typed for a session once it is deleted, not when the delete fails", async () => {
    const draftKey = threadDraftKey("older")
    const typed = { text: "unsent", model: "m", files: [new File(["x"], "x.png")] }
    updateDraft(draftKey, typed)
    backend.failsDelete = true
    try {
      render(<SessionsScreen />)
      await rowTitles(4)
      fireEvent.click(screen.getByRole("button", { name: "Actions of Thread older" }))
      fireEvent.click(await screen.findByRole("button", { name: "Delete" }))
      fireEvent.click(await screen.findByRole("button", { name: "Yes, delete this session" }))
      await screen.findByText(/Engine unavailable/)
      expect(readDraft(draftKey)).toMatchObject(typed)

      backend.failsDelete = false
      fireEvent.click(screen.getByRole("button", { name: "Yes, delete this session" }))
      expect(await rowTitles(3)).not.toContain("Thread older")
      await waitFor(() => expect(readDraft(draftKey)).toMatchObject({ text: "", model: null, files: [] }))
    } finally {
      forgetDraft(draftKey)
    }
  })

  it("forgets the drafts of a chat and its branch once it is deleted, not when the delete fails", async () => {
    const draftKeys = ["notes/c1.json", "notes/branch.json"].map(chatDraftKey)
    const drafts = () => draftKeys.map((key) => readDraft(key).text)
    draftKeys.forEach((key) => updateDraft(key, { text: "unsent" }))
    backend.failsDelete = true
    try {
      render(<SessionsScreen />)
      await rowTitles(4)
      fireEvent.click(screen.getByRole("button", { name: "Actions of Chat notes/c1.json" }))
      fireEvent.click(await screen.findByRole("button", { name: "Delete" }))
      fireEvent.click(await screen.findByRole("button", { name: "Yes, delete this chat" }))
      await screen.findByText(/Engine unavailable/)
      expect(drafts()).toEqual(["unsent", "unsent"])

      backend.failsDelete = false
      fireEvent.click(screen.getByRole("button", { name: "Yes, delete this chat" }))
      await waitFor(() => expect(drafts()).toEqual(["", ""]))
    } finally {
      draftKeys.forEach(forgetDraft)
    }
  })

  it("links thread rows to the thread route and chat rows to the chat route", async () => {
    render(<SessionsScreen />)
    await rowTitles(4)
    expect(screen.getByRole("link", { name: /Thread busy/ })).toHaveAttribute("href", threadHref("busy"))
    expect(screen.getByRole("link", { name: /Chat notes\/c1\.json/ })).toHaveAttribute("href", chatHref("notes/c1.json"))
    expect(screen.getByRole("link", { name: /Chat c2\.json/ })).toHaveAttribute("href", chatHref("c2.json"))
  })

  it("narrows agents, chats and a search to the picked project, kept until every project is picked again", async () => {
    backend.threads = [
      thread("main", "2026-01-05T00:00:00Z", { cwd: "/git/pde_frog/src" }),
      thread("slot", "2026-01-04T00:00:00Z", { cwd: "/git/worktrees/pde_frog/slot-3" }),
      thread("other", "2026-01-03T00:00:00Z", { cwd: "/git/other" }),
      thread("loose", "2026-01-02T00:00:00Z", { cwd: "/elsewhere/notes" }),
    ]
    backend.chats = [chat("p/c1.json", "2026-01-01T00:00:00Z", "pde-frog"), chat("c2.json", "2025-12-31T00:00:00Z")]
    backend.projects = [{ slug: "pde-frog", name: "PDE Frog", archived: false, folder: "/git/pde_frog" }]
    backend.threadSearch.set("needle", ["slot", "other"])
    const pick = (from: string, to: string) => {
      fireEvent.click(screen.getByRole("button", { name: `Project: ${from}` }))
      fireEvent.click(within(screen.getByRole("dialog", { name: "Project" })).getByRole("button", { name: new RegExp(`^${to}`) }))
    }
    const first = render(<SessionsScreen />)
    await rowTitles(6)
    fireEvent.click(screen.getByRole("button", { name: "Project: All projects" }))
    await waitFor(() => expect(within(screen.getByRole("dialog")).getAllByRole("button").map((button) => button.firstChild?.firstChild?.textContent).filter(Boolean))
      .toEqual(["All projects", "pde_frog", "other", "notes"]))
    fireEvent.click(screen.getByRole("button", { name: "Close" }))

    pick("All projects", "pde_frog")
    expect(await rowTitles(3)).toEqual(["Thread main", "Thread slot", "Chat p/c1.json"])
    fireEvent.click(screen.getByRole("button", { name: "Chats" }))
    expect(await rowTitles(1)).toEqual(["Chat p/c1.json"])
    fireEvent.click(screen.getByRole("button", { name: "All" }))
    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "needle" } })
    await waitFor(() => expect(screen.queryByText("Thread main")).not.toBeInTheDocument())
    expect(await rowTitles(1)).toEqual(["Thread slot"])

    // A session opened and left again
    first.unmount()
    render(<SessionsScreen />)
    expect(await rowTitles(3)).toContain("Thread slot")
    pick("pde_frog", "All projects")
    expect(await rowTitles(6)).toHaveLength(6)
  })

  it("groups a project's chats with the agent sessions of its folder, whatever the folder is called", async () => {
    backend.threads = [thread("main", "2026-01-05T00:00:00Z", { cwd: "/git/pde_frog" })]
    backend.chats = [chat("t/c1.json", "2026-01-01T00:00:00Z", "thesis")]
    backend.projects = [{ slug: "thesis", name: "Thesis", archived: false, folder: "/git/pde_frog" }]
    render(<SessionsScreen />)
    await rowTitles(2)

    fireEvent.click(screen.getByRole("button", { name: "Project: All projects" }))
    const sheet = within(screen.getByRole("dialog", { name: "Project" }))
    await waitFor(() => expect(sheet.queryByRole("button", { name: /^thesis/ })).not.toBeInTheDocument())
    fireEvent.click(sheet.getByRole("button", { name: /^pde_frog/ }))
    expect(await rowTitles(2)).toEqual(["Thread main", "Chat t/c1.json"])
    // The pick outlives the screen
    fireEvent.click(screen.getByRole("button", { name: "Project: pde_frog" }))
    fireEvent.click(within(screen.getByRole("dialog", { name: "Project" })).getByRole("button", { name: /^All projects/ }))
  })

  it("keeps the picked project while the lists load and shows every project once its last session is gone", async () => {
    backend.threads = [thread("frog", "2026-01-05T00:00:00Z", { cwd: "/git/pde_frog" }), thread("other", "2026-01-03T00:00:00Z", { cwd: "/git/other" })]
    backend.chats = []
    const first = render(<SessionsScreen />)
    await rowTitles(2)
    fireEvent.click(screen.getByRole("button", { name: "Project: All projects" }))
    fireEvent.click(await within(screen.getByRole("dialog", { name: "Project" })).findByRole("button", { name: /^pde_frog/ }))
    expect(await rowTitles(1)).toEqual(["Thread frog"])
    first.unmount()

    backend.threads = [backend.threads[1]]
    const chats = Promise.withResolvers<Response>()
    vi.mocked(fetch).mockImplementation((input, init) => String(input instanceof Request ? input.url : input).includes("/chat-histories/all") ? chats.promise : fakeFetch(input, init))
    render(<SessionsScreen />)
    expect(screen.getByRole("button", { name: "Project: pde_frog" })).toBeInTheDocument()
    chats.resolve(json({ chats: [] }))
    await screen.findByRole("button", { name: "Project: All projects" })
    expect(await rowTitles(1)).toEqual(["Thread other"])
    vi.mocked(fetch).mockImplementation(fakeFetch)
  })
})
