import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ChromeTabContext, TabContext, type Tab } from "@/contexts/TabContext"
import { ApiError, type PiRepository, type PiSearchHit, type PiSessionInfo } from "@/lib/backend/api"
import type { PiSessionStatus } from "../sessionStore"
import { PiSessionPicker } from "../PiSessionPicker"
import { FACTORY_VIEW_STORAGE_KEY } from "../factoryView"
import { CARD_FIXTURES } from "./factoryCardFixtures"

const pi = vi.hoisted(() => ({
  sessions: [] as PiSessionInfo[],
  repositories: [] as PiRepository[],
  statuses: {} as Record<string, PiSessionStatus>,
  search: vi.fn<(query: string, filter?: { profile?: string }) => Promise<PiSearchHit[]>>(),
  archive: vi.fn<(sessionId: string) => Promise<PiSessionInfo>>(),
  close: vi.fn<(sessionId: string) => Promise<void>>(),
  focus: vi.fn(),
  entries: vi.fn(async () => ({ entries: [], leafId: null })),
}))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useHostAccess: () => true,
}))
vi.mock("../sessionStore", () => ({
  usePiSessions: () => ({ sessions: pi.sessions, loading: false, error: null }),
  usePiRepositories: () => pi.repositories,
  usePiSessionStatus: (sessionId: string): PiSessionStatus => pi.statuses[sessionId] ?? { running: false, waiting: false, unread: false, failed: false },
  refreshPiSessions: vi.fn(),
  searchPiSessions: (query: string, filter?: { profile?: string }) => pi.search(query, filter),
}))
vi.mock("../searchFocus", () => ({ focusPiSearchHit: (...args: unknown[]) => pi.focus(...args) }))
vi.mock("@/lib/backend/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/backend/api")>(),
  archivePiSession: (sessionId: string) => pi.archive(sessionId),
  closePiSession: (sessionId: string) => pi.close(sessionId),
  fetchPiSessionEntries: pi.entries,
}))

const HOUR = 60 * 60 * 1000

function piSession(sessionId: string, ageMs: number, extra: Partial<PiSessionInfo> = {}): PiSessionInfo {
  const at = new Date(Date.now() - ageMs).toISOString()
  return {
    sessionId, sessionPath: `/s/${sessionId}.jsonl`, cwd: "/git/proj", machine: "local", createdAt: at, modifiedAt: at,
    firstMessage: sessionId, messageCount: 1, tokens: 0, live: null, pinned: false, archived: false, ...extra,
  }
}

const live = { running: true, waiting: false, attached: 1 }

const TAB: Tab = { id: "tab", chatId: "chat", historyFile: null, title: null, config: {} as Tab["config"], projectSlug: null, workspaceItem: null, itemHidden: false }

function renderPicker(onOpenItem = vi.fn(), tab: Tab = TAB) {
  render(<TabContext.Provider value={{ tab, isActive: true, setModeLabel: vi.fn(), updateConfig: vi.fn(), hideItem: vi.fn(), dropItem: vi.fn(), setWorkspaceItem: vi.fn(), setHistoryFile: vi.fn(), setTitle: vi.fn() }}>
    <PiSessionPicker onOpenItem={onOpenItem} />
  </TabContext.Provider>)
  fireEvent.keyDown(window, { key: "a", altKey: true })
  return onOpenItem
}

afterEach(() => {
  sessionStorage.clear()
  cleanup()
  pi.sessions = []
  pi.repositories = []
  pi.statuses = {}
  pi.search.mockReset()
  pi.archive.mockReset()
  pi.close.mockReset()
})

describe("PiSessionPicker", () => {
  it("opens on Alt+A with every session newest first, its age, tokens and directory, marks them, and opens a picked one", () => {
    pi.repositories = [{ name: "proj", path: "/git/proj" }]
    pi.sessions = [
      piSession("old", 3 * HOUR),
      piSession("busy", 2 * HOUR, { live, tokens: 84_300 }),
      piSession("fresh", HOUR, { cwd: "/git/worktrees/proj/feat" }),
    ]
    pi.statuses = { busy: { running: true, waiting: false, unread: false, failed: false }, fresh: { running: false, waiting: false, unread: true, failed: false } }
    const onOpenItem = renderPicker()

    expect(screen.getAllByRole("option").map((option) => option.textContent?.split(/\dh/)[0])).toEqual(["fresh", "busy", "old"])
    expect(screen.getByRole("option", { name: /busy/ })).toHaveTextContent("2h84k/git/proj")
    expect(within(screen.getByRole("option", { name: /busy/ })).getByRole("img", { name: "Running" })).toBeInTheDocument()
    expect(within(screen.getByRole("option", { name: /fresh/ })).getByRole("img", { name: "Unread" })).toBeInTheDocument()
    expect(screen.getByRole("option", { name: /fresh/ })).toHaveTextContent("feat")

    fireEvent.click(screen.getByRole("option", { name: /fresh/ }))
    expect(onOpenItem).toHaveBeenCalledWith({ kind: "pi", path: "proj", projectSlug: null, pi: { sessionId: "fresh", repo: "proj" } })
  })

  it("starts highlighted on the front tab's session, not the newest one", () => {
    pi.sessions = [piSession("old", 3 * HOUR), piSession("busy", 2 * HOUR)]
    const tab: Tab = { ...TAB, workspaceItem: { kind: "pi", path: "proj", projectSlug: null, pi: { sessionId: "old", repo: "proj" } } }
    renderPicker(vi.fn(), tab)

    expect(screen.getByRole("option", { name: /old/ })).toHaveAttribute("aria-selected", "true")
    expect(screen.getByRole("option", { name: /busy/ })).toHaveAttribute("aria-selected", "false")
  })

  it("archiving the front tab's session drops the tab to the start page and keeps the picker open", async () => {
    pi.sessions = [piSession("current", HOUR), piSession("other", 2 * HOUR)]
    pi.archive.mockImplementation(async (sessionId) => piSession(sessionId, HOUR, { archived: true }))
    const dropItem = vi.fn()
    const tab: Tab = { ...TAB, workspaceItem: { kind: "pi", path: "proj", projectSlug: null, pi: { sessionId: "current", repo: "proj" } } }
    render(<TabContext.Provider value={{ tab, isActive: true, setModeLabel: vi.fn(), updateConfig: vi.fn(), hideItem: vi.fn(), dropItem, setWorkspaceItem: vi.fn(), setHistoryFile: vi.fn(), setTitle: vi.fn() }}>
      <PiSessionPicker onOpenItem={vi.fn()} />
    </TabContext.Provider>)
    fireEvent.keyDown(window, { key: "a", altKey: true })

    // The front tab's session starts highlighted, Delete archives it
    await act(async () => { fireEvent.keyDown(screen.getByRole("combobox", { name: "Search sessions…" }), { key: "Delete" }) })
    expect(pi.archive).toHaveBeenCalledWith("current")
    expect(dropItem).toHaveBeenCalled()
    expect(screen.getByRole("dialog", { name: "Agents" })).toBeInTheDocument()
  })

  it("archiving another session leaves the front tab alone", async () => {
    pi.sessions = [piSession("current", HOUR), piSession("other", 2 * HOUR)]
    pi.archive.mockImplementation(async (sessionId) => piSession(sessionId, HOUR, { archived: true }))
    const dropItem = vi.fn()
    const tab: Tab = { ...TAB, workspaceItem: { kind: "pi", path: "proj", projectSlug: null, pi: { sessionId: "current", repo: "proj" } } }
    render(<TabContext.Provider value={{ tab, isActive: true, setModeLabel: vi.fn(), updateConfig: vi.fn(), hideItem: vi.fn(), dropItem, setWorkspaceItem: vi.fn(), setHistoryFile: vi.fn(), setTitle: vi.fn() }}>
      <PiSessionPicker onOpenItem={vi.fn()} />
    </TabContext.Provider>)
    fireEvent.keyDown(window, { key: "a", altKey: true })

    const search = screen.getByRole("combobox", { name: "Search sessions…" })
    fireEvent.keyDown(search, { key: "ArrowDown" })
    await act(async () => { fireEvent.keyDown(search, { key: "Delete" }) })
    expect(pi.archive).toHaveBeenCalledWith("other")
    expect(dropItem).not.toHaveBeenCalled()
  })

  it("stops a running session's child before archiving it, the front tab falls back to the start page", async () => {
    pi.sessions = [piSession("current", HOUR, { live })]
    pi.archive.mockImplementation(async (sessionId) => piSession(sessionId, HOUR, { archived: true }))
    const dropItem = vi.fn()
    const tab: Tab = { ...TAB, workspaceItem: { kind: "pi", path: "proj", projectSlug: null, pi: { sessionId: "current", repo: "proj" } } }
    render(<TabContext.Provider value={{ tab, isActive: true, setModeLabel: vi.fn(), updateConfig: vi.fn(), hideItem: vi.fn(), dropItem, setWorkspaceItem: vi.fn(), setHistoryFile: vi.fn(), setTitle: vi.fn() }}>
      <PiSessionPicker onOpenItem={vi.fn()} />
    </TabContext.Provider>)
    fireEvent.keyDown(window, { key: "a", altKey: true })

    await act(async () => { fireEvent.keyDown(screen.getByRole("combobox", { name: "Search sessions…" }), { key: "Delete" }) })
    expect(pi.close).toHaveBeenCalledWith("current")
    expect(pi.archive).toHaveBeenCalledWith("current")
    expect(dropItem).toHaveBeenCalled()
    expect(screen.getByRole("dialog", { name: "Agents" })).toBeInTheDocument()
  })

  it("stops the child and retries when a running session races the archive (409 live)", async () => {
    pi.sessions = [piSession("current", HOUR)]
    pi.archive.mockRejectedValueOnce(new ApiError("live", 409)).mockImplementation(async (sessionId) => piSession(sessionId, HOUR, { archived: true }))
    renderPicker()

    await act(async () => { fireEvent.keyDown(screen.getByRole("combobox", { name: "Search sessions…" }), { key: "Delete" }) })
    expect(pi.close).toHaveBeenCalledWith("current")
    expect(pi.archive).toHaveBeenCalledTimes(2)
  })

  it("searches the transcripts while typing and shows the matched text of each hit beside title matches", async () => {
    pi.repositories = [{ name: "proj", path: "/git/proj" }]
    const titled = piSession("refactor tabs", HOUR)
    const other = piSession("unrelated", 2 * HOUR)
    pi.sessions = [titled, other]
    pi.search.mockResolvedValue([
      { session: titled, snippet: "about refactor", entryId: "e1", matches: [] },
      { session: other, snippet: "…we should refactor the store…", entryId: "e2", matches: [] },
    ])
    const onOpenItem = renderPicker()

    fireEvent.change(screen.getByRole("combobox", { name: "Search sessions…" }), { target: { value: "refactor" } })
    await waitFor(() => expect(pi.search).toHaveBeenCalledWith("refactor", { profile: "coding" }))
    const content = await screen.findByRole("group", { name: "Content" })
    expect(within(screen.getByRole("group", { name: "Sessions" })).getByRole("option", { name: /refactor tabs/ })).toBeInTheDocument()
    const hit = within(content).getByRole("option")
    expect(hit).toHaveTextContent("unrelated")
    expect(hit).toHaveTextContent("…we should refactor the store…")

    fireEvent.click(hit)
    expect(onOpenItem).toHaveBeenCalledWith({ kind: "pi", path: "proj", projectSlug: null, pi: { sessionId: "unrelated", repo: "proj" } })
  })

  it("lists a session's hits by content and opens the picked one at that hit", async () => {
    pi.repositories = [{ name: "proj", path: "/git/proj" }]
    const other = piSession("unrelated", 2 * HOUR)
    pi.sessions = [other]
    const first = { entryId: "e2", ordinal: 0, quality: 1, before: "…we should ", match: "refactor", after: " the store…" }
    const second = { entryId: "e5", ordinal: 1, quality: 0.8, before: "and ", match: "refactoring", after: " later" }
    pi.search.mockResolvedValue([{ session: other, snippet: "…we should refactor the store…", entryId: "e2", matches: [first, second] }])
    const onOpenItem = renderPicker()

    fireEvent.change(screen.getByRole("combobox", { name: "Search sessions…" }), { target: { value: " refactor " } })
    const rows = within(await screen.findByRole("group", { name: "Content" })).getAllByRole("option")
    expect(rows).toHaveLength(2)
    expect(rows[0]).toHaveTextContent("unrelated")
    expect(rows[1]).toHaveTextContent("and refactoring later")
    expect(rows[1]).not.toHaveTextContent("unrelated")

    fireEvent.click(rows[1])
    expect(pi.focus).toHaveBeenCalledWith("unrelated", "refactor", second, [first, second])
    expect(onOpenItem).toHaveBeenCalledWith({ kind: "pi", path: "proj", projectSlug: null, pi: { sessionId: "unrelated", repo: "proj" } })
  })

  it("archives the highlighted session on Delete at the search's end", async () => {
    pi.sessions = [piSession("first", HOUR), piSession("second", 2 * HOUR)]
    pi.archive.mockImplementation(async (sessionId) => piSession(sessionId, HOUR, { archived: true }))
    renderPicker()

    await act(async () => { fireEvent.keyDown(screen.getByRole("combobox", { name: "Search sessions…" }), { key: "Delete" }) })
    expect(pi.archive).toHaveBeenCalledWith("first")
    expect(screen.queryByRole("option", { name: /first/ })).not.toBeInTheDocument()
    expect(screen.getByRole("option", { name: /second/ })).toBeInTheDocument()
  })

  it("says why an archive failed in words, not pi-host's code", async () => {
    pi.sessions = [piSession("first", HOUR)]
    pi.archive.mockRejectedValue(new ApiError("live", 409))
    renderPicker()

    await act(async () => { fireEvent.keyDown(screen.getByRole("combobox", { name: "Search sessions…" }), { key: "Delete" }) })
    expect(screen.getByText("Session is running")).toBeInTheDocument()
    expect(screen.queryByText("live")).not.toBeInTheDocument()
    expect(screen.getByRole("option", { name: /first/ })).toBeInTheDocument()
  })

  it("reads no preview ahead for a running session, however often the list refreshes", async () => {
    const tab = { tab: TAB, isActive: true, setModeLabel: vi.fn(), updateConfig: vi.fn(), hideItem: vi.fn(), dropItem: vi.fn(), setWorkspaceItem: vi.fn(), setHistoryFile: vi.fn(), setTitle: vi.fn() }
    const picker = () => <TabContext.Provider value={tab}><PiSessionPicker onOpenItem={vi.fn()} /></TabContext.Provider>
    const idle = piSession("idle", 2 * HOUR)
    pi.sessions = [idle, piSession("busy", HOUR, { live })]
    const { rerender } = render(picker())
    await waitFor(() => expect(pi.entries).toHaveBeenCalledWith("idle", { turns: 6 }))
    pi.entries.mockClear()

    for (let refresh = 1; refresh <= 5; refresh++) {
      pi.sessions = [idle, piSession("busy", HOUR - refresh * 1000, { live })]
      rerender(picker())
      await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)) })
    }
    expect(pi.entries).toHaveBeenCalledTimes(0)
  })

  it("previews a session in the front tab's factory view (Alt+V text)", async () => {
    sessionStorage.setItem(`${FACTORY_VIEW_STORAGE_KEY}:${TAB.id}`, "text")
    const at = new Date(0).toISOString()
    pi.entries.mockResolvedValueOnce({ leafId: "n", entries: [
      { type: "message", id: "a", parentId: null, timestamp: at, message: { role: "user", content: "Start", timestamp: 1 } },
      { type: "custom_message", id: "n", parentId: "a", timestamp: at, customType: "factory-notice", content: "factory: task asks", display: true, details: { key: "k", card: CARD_FIXTURES.task } },
    ] } as never)
    pi.sessions = [piSession("waves", HOUR)]
    render(<ChromeTabContext.Provider value={{ tab: TAB, isActive: true, setModeLabel: vi.fn(), updateConfig: vi.fn(), hideItem: vi.fn(), dropItem: vi.fn(), setWorkspaceItem: vi.fn(), setHistoryFile: vi.fn(), setTitle: vi.fn() }}>
      <PiSessionPicker onOpenItem={vi.fn()} />
    </ChromeTabContext.Provider>)
    fireEvent.keyDown(window, { key: "a", altKey: true })
    await waitFor(() => expect(document.querySelector("[data-agent-text]")).not.toBeNull())
  })
})
