// Tests the picker of agent sessions.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { TabContext, type Tab } from "@/contexts/TabContext"
import { appendComposerDraft, composerDraftText, forgetComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { ApiError, liveThread, type PiRepository, resetResources } from "@/lib/client"
import type { ThreadSearchResult, ThreadSummary, TranscriptItem } from "@/lib/domain/threads"
import { piDraftKey } from "../composerInput"
import { PiSessionPicker } from "../PiSessionPicker"

const HOUR = 60 * 60 * 1000

const pi = vi.hoisted(() => {
  return {
    threads: [] as ThreadSummary[],
    repositories: [] as PiRepository[],
    search: vi.fn<(query: string) => Promise<ThreadSearchResult[]>>(),
    archive: vi.fn<(threadId: string, archived: boolean) => Promise<void>>(),
    remove: vi.fn<(threadId: string) => Promise<void>>(),
    pin: vi.fn<(threadId: string, pinned: boolean) => Promise<void>>(),
    items: vi.fn<(threadId: string, signal?: AbortSignal) => Promise<TranscriptItem[]>>(async () => []),
    listFailure: null as Error | null,
    unmerged: [] as string[],
    focus: vi.fn(),
  }
})
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useHostAccess: () => true,
}))
// "fresh" was read before its last change: the read mark the store finds on load
vi.mock("@/lib/storage", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/storage")>(),
  readStorage: (key: string) => (key === "thread-read-marks" ? JSON.stringify({ fresh: new Date(0).toISOString() }) : null),
  writeStorage: () => {},
}))
vi.mock("../searchFocus", () => ({ focusThreadSearchHit: (...args: unknown[]) => pi.focus(...args) }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchThreads: async () => {
    if (pi.listFailure) throw pi.listFailure
    return pi.threads
  },
  fetchPiRepositories: async () => pi.repositories,
  readUnmergedThreads: async () => pi.unmerged,
  searchThreads: (query: string) => pi.search(query),
  archiveThread: async (threadId: string, archived: boolean) => {
    await pi.archive(threadId, archived)
    pi.threads = pi.threads.map((listed) => (listed.threadId === threadId ? { ...listed, archived } : listed))
  },
  pinThread: async (threadId: string, pinned: boolean) => {
    await pi.pin(threadId, pinned)
    pi.threads = pi.threads.map((listed) => (listed.threadId === threadId ? { ...listed, pinned } : listed))
  },
  deleteThread: async (threadId: string) => {
    await pi.remove(threadId)
    pi.threads = pi.threads.filter((listed) => listed.threadId !== threadId)
  },
  fetchThreadItems: async (threadId: string, { signal }: { signal?: AbortSignal } = {}) => ({ items: await pi.items(threadId, signal), earlier: null }),
  fetchThread: async (threadId: string) => pi.threads.find((listed) => listed.threadId === threadId),
  fetchThreadCheckpoints: async () => [],
  fetchThreadPending: async () => [],
  fetchThreadContextUsage: async () => null,
  fetchThreadUiParts: async () => [],
  fetchThreadToolStatus: async () => [],
}))
/** A socket that never opens: the lists are read over HTTP only. */
vi.stubGlobal("WebSocket", class { static OPEN = 1; readyState = 0; send() {} close() {} })

function thread(threadId: string, ageMs: number, extra: Partial<ThreadSummary> = {}): ThreadSummary {
  const at = new Date(Date.now() - ageMs).toISOString()
  return {
    threadId, title: threadId, cwd: "/git/proj", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null, ...extra,
  }
}

const TAB: Tab = { id: "tab", chatId: "chat", historyFile: null, title: null, config: {} as Tab["config"], projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false }

const tabShowing = (threadId: string): Tab => ({ ...TAB, workspaceItem: { kind: "pi", path: "proj", projectSlug: null, pi: { threadId, repo: "/git/proj" } } })

const threadItemOf = (threadId: string, cwd = "/git/proj") => ({ kind: "pi", path: cwd.split("/").at(-1), projectSlug: null, pi: { threadId, repo: cwd } })

async function archiveHighlighted() {
  fireEvent.keyDown(searchBox(), { key: "Delete" })
  await act(async () => { fireEvent.keyDown(searchBox(), { key: "a" }) })
}

/** Pick the session named `name` under the Archive stop, the last one, which restores it. */
async function restoreFromArchive(name: RegExp) {
  fireEvent.keyDown(searchBox(), { key: "Tab", shiftKey: true })
  await act(async () => { fireEvent.click(screen.getByRole("option", { name })) })
}

async function openPicker() {
  if (screen.queryByRole("dialog", { name: "Agents" })) return
  await act(async () => { fireEvent.keyDown(window, { key: "a", altKey: true }) })
}

/** The picker opened by Alt+A in `tab`, once its list is read. */
async function renderPicker(onOpenItem = vi.fn(), tab: Tab = TAB, dropItem = vi.fn(), shown = pi.threads.length) {
  render(<TabContext.Provider value={{ tab, isActive: true, updateConfig: vi.fn(), hideItem: vi.fn(), dropItem, setWorkspaceItem: vi.fn(), setHistoryFile: vi.fn(), setTitle: vi.fn() }}>
    <PiSessionPicker onOpenItem={onOpenItem} />
  </TabContext.Provider>)
  fireEvent.keyDown(window, { key: "a", altKey: true })
  await waitFor(() => expect(screen.queryAllByRole("option")).toHaveLength(shown))
  return onOpenItem
}

const requestedIds = () => pi.items.mock.calls.map(([threadId]) => threadId)

const searchBox = () => screen.getByRole("combobox", { name: "Search sessions…" })

afterEach(() => {
  cleanup()
  resetResources()
  pi.threads = []
  pi.repositories = []
  pi.search.mockReset()
  pi.archive.mockReset()
  pi.unmerged = []
  pi.remove.mockReset()
  pi.pin.mockReset()
  pi.focus.mockReset()
  pi.items.mockReset().mockImplementation(async () => [])
  pi.listFailure = null
})

describe("PiSessionPicker", () => {
  it("opens on Alt+A with every session newest first, its age, project and worktree, marks them, and opens a picked one", async () => {
    pi.repositories = [{ name: "proj", path: "/git/proj", worktrees_path: "/git/worktrees/proj" }]
    pi.threads = [
      thread("old", 3 * HOUR),
      thread("busy", 2 * HOUR, { status: "running" }),
      thread("fresh", HOUR, { cwd: "/git/worktrees/proj/feat" }),
    ]
    const onOpenItem = await renderPicker()
    await waitFor(() => expect(screen.getByRole("option", { name: /fresh/ })).toHaveTextContent("1hproj · feat"))

    expect(screen.getAllByRole("option").map((option) => option.textContent?.split(/\dh/)[0])).toEqual(["fresh", "busy", "old"])
    expect(screen.getByRole("option", { name: /busy/ })).toHaveTextContent("2hproj")
    expect(within(screen.getByRole("option", { name: /busy/ })).getByRole("img", { name: "Running" })).toBeInTheDocument()
    expect(within(screen.getByRole("option", { name: /fresh/ })).getByRole("img", { name: "Unread" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("option", { name: /fresh/ }))
    await waitFor(() => expect(onOpenItem).toHaveBeenCalledWith(threadItemOf("fresh", "/git/worktrees/proj/feat")))
  })

  it("starts highlighted on the front tab's thread, not the newest one", async () => {
    pi.threads = [thread("old", 3 * HOUR), thread("busy", 2 * HOUR)]
    await renderPicker(vi.fn(), tabShowing("old"))

    expect(screen.getByRole("option", { name: /old/ })).toHaveAttribute("aria-selected", "true")
    expect(screen.getByRole("option", { name: /busy/ })).toHaveAttribute("aria-selected", "false")
  })

  it("Ctrl+P pins and unpins the highlighted row, with the panel closed the front tab's thread", async () => {
    pi.threads = [thread("old", 3 * HOUR), thread("busy", 2 * HOUR)]
    await renderPicker(vi.fn(), tabShowing("old"))
    const marked = () => screen.queryAllByRole("img", { name: "Pinned" }).map((mark) => mark.closest('[role="option"]')?.textContent?.split(/\dh/)[0])

    await act(async () => { fireEvent.keyDown(searchBox(), { key: "p", ctrlKey: true }) })
    await waitFor(() => expect(marked()).toEqual(["old"]))

    await act(async () => { fireEvent.keyDown(window, { key: "a", altKey: true }) })
    await act(async () => { fireEvent.keyDown(window, { key: "p", ctrlKey: true }) })
    await openPicker()
    await waitFor(() => expect(screen.queryAllByRole("option")).toHaveLength(2))
    expect(marked()).toEqual([])
  })

  it("says why a Ctrl+P with the panel closed failed, and leaves the key alone without a thread in front", async () => {
    pi.threads = [thread("old", 3 * HOUR)]
    await renderPicker(vi.fn(), tabShowing("old"))
    await act(async () => { fireEvent.keyDown(window, { key: "a", altKey: true }) })
    pi.pin.mockRejectedValue(new Error("no backend"))
    await act(async () => { fireEvent.keyDown(window, { key: "p", ctrlKey: true }) })
    await waitFor(() => expect(screen.getByRole("dialog", { name: "Agents" })).toHaveTextContent("no backend"))
    cleanup()

    await renderPicker()
    await act(async () => { fireEvent.keyDown(window, { key: "a", altKey: true }) })
    expect(fireEvent.keyDown(window, { key: "p", ctrlKey: true })).toBe(true)
  })

  it("archiving the front tab's thread drops the tab to the start page and keeps the picker open", async () => {
    pi.threads = [thread("current", HOUR), thread("other", 2 * HOUR)]
    pi.archive.mockResolvedValue()
    const dropItem = vi.fn()
    await renderPicker(vi.fn(), tabShowing("current"), dropItem)

    // The front tab's thread starts highlighted, Delete archives it
    await archiveHighlighted()
    expect(pi.archive).toHaveBeenCalledWith("current", true)
    expect(dropItem).toHaveBeenCalled()
    expect(screen.getByRole("dialog", { name: "Agents" })).toBeInTheDocument()
  })

  it("archiving another thread leaves the front tab alone", async () => {
    pi.threads = [thread("current", HOUR), thread("other", 2 * HOUR)]
    pi.archive.mockResolvedValue()
    const dropItem = vi.fn()
    await renderPicker(vi.fn(), tabShowing("current"), dropItem)

    fireEvent.keyDown(searchBox(), { key: "ArrowDown" })
    await archiveHighlighted()
    expect(pi.archive).toHaveBeenCalledWith("other", true)
    expect(dropItem).not.toHaveBeenCalled()
  })

  it("searches the transcripts while typing and shows the matched text of each hit beside title matches", async () => {
    pi.repositories = [{ name: "proj", path: "/git/proj", worktrees_path: "/git/worktrees/proj" }]
    pi.threads = [thread("refactor tabs", HOUR), thread("unrelated", 2 * HOUR)]
    pi.search.mockResolvedValue([
      { threadId: "refactor tabs", hits: [{ itemId: "e1", ordinal: 0, snippet: "about refactor" }] },
      { threadId: "unrelated", hits: [{ itemId: "e2", ordinal: 0, snippet: "…we should refactor the store…" }] },
    ])
    const onOpenItem = await renderPicker()

    fireEvent.change(searchBox(), { target: { value: "refactor" } })
    await waitFor(() => expect(pi.search).toHaveBeenCalledWith("refactor"))
    const content = await screen.findByRole("group", { name: "Content" })
    expect(within(screen.getByRole("group", { name: "Sessions" })).getByRole("option", { name: /refactor tabs/ })).toBeInTheDocument()
    const hit = within(content).getByRole("option")
    expect(hit).toHaveTextContent("unrelated")
    expect(hit).toHaveTextContent("…we should refactor the store…")

    fireEvent.click(hit)
    await waitFor(() => expect(onOpenItem).toHaveBeenCalledWith(threadItemOf("unrelated")))
  })

  it("lists a thread's hits by content and opens the picked one at that hit", async () => {
    pi.threads = [thread("unrelated", 2 * HOUR)]
    const first = { itemId: "e2", ordinal: 0, snippet: "…we should refactor the store…" }
    const second = { itemId: "e5", ordinal: 1, snippet: "and refactoring later" }
    pi.search.mockResolvedValue([{ threadId: "unrelated", hits: [first, second] }])
    const onOpenItem = await renderPicker()

    fireEvent.change(searchBox(), { target: { value: " refactor " } })
    const rows = within(await screen.findByRole("group", { name: "Content" })).getAllByRole("option")
    expect(rows).toHaveLength(2)
    expect(rows[0]).toHaveTextContent("unrelated")
    expect(rows[1]).toHaveTextContent("and refactoring later")
    expect(rows[1]).not.toHaveTextContent("unrelated")

    fireEvent.click(rows[1])
    expect(pi.focus).toHaveBeenCalledWith("unrelated", "refactor", second, [first, second])
    await waitFor(() => expect(onOpenItem).toHaveBeenCalledWith(threadItemOf("unrelated")))
  })

  it("archives the highlighted thread on Delete at the search's end", async () => {
    pi.threads = [thread("first", HOUR), thread("second", 2 * HOUR)]
    pi.archive.mockResolvedValue()
    await renderPicker()

    await archiveHighlighted()
    expect(pi.archive).toHaveBeenCalledWith("first", true)
    expect(screen.queryByRole("option", { name: /first/ })).not.toBeInTheDocument()
    expect(screen.getByRole("option", { name: /second/ })).toBeInTheDocument()
  })

  it("asks before it archives a thread with unmerged work, over the open picker", async () => {
    pi.threads = [thread("first", HOUR), thread("second", 2 * HOUR)]
    pi.unmerged = ["first"]
    pi.archive.mockResolvedValue()
    await renderPicker()

    await archiveHighlighted()
    const cancel = await screen.findByRole("button", { name: "Cancel" })
    fireEvent.mouseDown(cancel)
    await act(async () => { fireEvent.click(cancel) })
    expect(pi.archive).not.toHaveBeenCalled()
    expect(screen.getByRole("option", { name: /first/ })).toHaveAttribute("aria-selected", "true")
    expect(searchBox()).toHaveFocus()

    await archiveHighlighted()
    await act(async () => { fireEvent.click(await screen.findByRole("button", { name: "Archive" })) })
    await waitFor(() => expect(pi.archive).toHaveBeenCalledWith("first", true))
    await waitFor(() => expect(screen.queryByRole("option", { name: /first/ })).not.toBeInTheDocument())
  })

  it("deletes the highlighted thread on a second Delete and disarms on any other key", async () => {
    pi.threads = [thread("first", HOUR), thread("second", 2 * HOUR)]
    pi.remove.mockResolvedValue()
    await renderPicker()

    fireEvent.keyDown(searchBox(), { key: "Delete" })
    expect(screen.getByText(/Delete again to delete/)).toBeInTheDocument()
    fireEvent.keyDown(searchBox(), { key: "ArrowDown" })
    fireEvent.keyDown(searchBox(), { key: "Delete" })
    expect(pi.remove).not.toHaveBeenCalled()
    await act(async () => { fireEvent.keyDown(searchBox(), { key: "Delete" }) })
    expect(pi.remove).toHaveBeenCalledWith("second")
    expect(pi.archive).not.toHaveBeenCalled()
  })

  it.each([
    { change: "a delete", key: "Delete", failure: null, draft: "" },
    { change: "a failed delete", key: "Delete", failure: new ApiError("Engine unavailable", 503), draft: "unsent" },
    { change: "archiving", key: "a", failure: null, draft: "unsent" },
  ])("leaves the draft “$draft” after $change", async ({ key, failure, draft }) => {
    const draftKey = piDraftKey("first")
    appendComposerDraft(draftKey, "unsent")
    pi.threads = [thread("first", HOUR)]
    if (failure) pi.remove.mockRejectedValue(failure)
    try {
      await renderPicker()
      fireEvent.keyDown(searchBox(), { key: "Delete" })
      await act(async () => { fireEvent.keyDown(searchBox(), { key }) })

      await waitFor(() => expect(key === "a" ? pi.archive : pi.remove).toHaveBeenCalled())
      if (failure) expect(await screen.findByText(failure.message)).toBeInTheDocument()
      await waitFor(() => expect(screen.queryAllByRole("option")).toHaveLength(failure ? 1 : 0))
      expect(composerDraftText(draftKey)).toBe(draft)
    } finally {
      forgetComposerDraft(draftKey)
    }
  })

  it("asks before it deletes a thread with unmerged work", async () => {
    pi.threads = [thread("first", HOUR), thread("second", 2 * HOUR)]
    pi.unmerged = ["first"]
    pi.remove.mockResolvedValue()
    await renderPicker()
    const deleteHighlighted = async () => {
      fireEvent.keyDown(searchBox(), { key: "Delete" })
      await act(async () => { fireEvent.keyDown(searchBox(), { key: "Delete" }) })
    }

    await deleteHighlighted()
    expect(await screen.findByText(/“first” has unmerged changes.*cannot be restored/)).toBeInTheDocument()
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Cancel" })) })
    expect(pi.remove).not.toHaveBeenCalled()

    await deleteHighlighted()
    await act(async () => { fireEvent.click(await screen.findByRole("button", { name: "Delete" })) })
    await waitFor(() => expect(pi.remove).toHaveBeenCalledWith("first"))
  })

  it("deletes a thread once although Delete is pressed again while its check runs", async () => {
    pi.threads = [thread("first", HOUR), thread("second", 2 * HOUR)]
    pi.remove.mockResolvedValue()
    await renderPicker()
    for (let press = 0; press < 4; press++) fireEvent.keyDown(searchBox(), { key: "Delete" })
    await act(async () => {})
    await waitFor(() => expect(pi.remove).toHaveBeenCalledWith("first"))
    expect(pi.remove).toHaveBeenCalledTimes(1)
  })

  it("lists archived threads under the Archive stop only, and Enter restores and opens one", async () => {
    pi.threads = [thread("live", HOUR), thread("old", 2 * HOUR, { archived: true })]
    pi.archive.mockResolvedValue()
    const onOpenItem = await renderPicker(vi.fn(), TAB, vi.fn(), 1)
    expect(screen.queryByRole("option", { name: /old/ })).not.toBeInTheDocument()

    // All, the project, then Archive
    fireEvent.keyDown(searchBox(), { key: "Tab", shiftKey: true })
    expect(screen.getByRole("option", { name: /old/ })).toBeInTheDocument()
    expect(screen.queryByRole("option", { name: /live/ })).not.toBeInTheDocument()
    await act(async () => { fireEvent.keyDown(searchBox(), { key: "Enter" }) })
    expect(pi.archive).toHaveBeenCalledWith("old", false)
    expect(onOpenItem).toHaveBeenCalledWith(threadItemOf("old"))
  })

  it("lists a session again that was archived and then restored", async () => {
    pi.threads = [thread("moved", HOUR), thread("other", 2 * HOUR)]
    await renderPicker()

    await archiveHighlighted()
    expect(screen.queryByRole("option", { name: /moved/ })).not.toBeInTheDocument()
    await restoreFromArchive(/moved/)

    await openPicker()
    expect(screen.getByRole("option", { name: /moved/ })).toBeInTheDocument()
  })

  it("shows a session in the Archive again that was restored and then archived", async () => {
    pi.threads = [thread("moved", HOUR, { archived: true }), thread("other", 2 * HOUR)]
    await renderPicker(vi.fn(), TAB, vi.fn(), 1)
    await restoreFromArchive(/moved/)

    await openPicker()
    fireEvent.keyDown(searchBox(), { key: "Home" })
    await archiveHighlighted()
    expect(pi.archive).toHaveBeenLastCalledWith("moved", true)
    expect(screen.queryByRole("option", { name: /moved/ })).not.toBeInTheDocument()

    fireEvent.keyDown(searchBox(), { key: "Tab", shiftKey: true })
    expect(screen.getByRole("option", { name: /moved/ })).toBeInTheDocument()
  })

  it("says why an archive failed and keeps the row", async () => {
    pi.threads = [thread("first", HOUR)]
    pi.archive.mockRejectedValue(new ApiError("Engine unavailable", 503))
    await renderPicker()

    await archiveHighlighted()
    expect(screen.getByText("Engine unavailable")).toBeInTheDocument()
    expect(screen.getByRole("option", { name: /first/ })).toBeInTheDocument()
  })

  it("reads only the highlighted row's preview, first, and its direct neighbours", async () => {
    pi.threads = ["one", "two", "three", "four", "five"].map((id, index) => thread(id, (index + 1) * HOUR))
    await renderPicker(vi.fn(), tabShowing("three"))

    await waitFor(() => expect(requestedIds()).toEqual(["three", "two", "four"]))
  })

  it("previews a thread held live and loaded without a request, and still reads one that is not held", async () => {
    pi.threads = [thread("held", HOUR), thread("not-held", 2 * HOUR)]
    pi.items.mockImplementation(async (threadId) => [
      { id: "question", turn: "turn", at: new Date().toISOString(), type: "user", content: [{ type: "text", text: `question of ${threadId}` }] },
    ])
    const { attach, reread } = liveThread("held")
    const release = attach()
    try {
      await reread()
      pi.items.mockClear()
      await renderPicker(vi.fn(), tabShowing("held"))

      // Looked up anew: the preview may be rendered again between finding it and the check
      await waitFor(() => expect(screen.getByText("question of held")).toBeInTheDocument())
      await waitFor(() => expect(requestedIds()).toEqual(["not-held"]))

      fireEvent.keyDown(searchBox(), { key: "ArrowDown" })
      expect(await screen.findByText("question of not-held")).toBeInTheDocument()
    } finally {
      release()
    }
  })

  it("requests nothing for rows passed by and aborts the reads it moved away from", async () => {
    pi.threads = ["a", "b", "c", "d", "e", "f"].map((id, index) => thread(`moving-${id}`, (index + 1) * HOUR))
    pi.items.mockImplementation(() => new Promise(() => {}))
    await renderPicker()
    await waitFor(() => expect(requestedIds()).toEqual(["moving-a", "moving-b"]))
    const signals = pi.items.mock.calls.map(([, signal]) => signal!)

    for (let step = 0; step < 4; step++) fireEvent.keyDown(searchBox(), { key: "ArrowDown" })

    expect(signals.map((signal) => signal.aborted)).toEqual([true, true])
    await waitFor(() => expect(requestedIds().slice(2)).toEqual(["moving-e", "moving-d", "moving-f"]))
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("holds only the most recently used previews and loads a dropped one again", async () => {
    const ids = Array.from({ length: 13 }, (_, index) => `held-${index + 1}`)
    pi.threads = ids.map((id, index) => thread(id, (index + 1) * HOUR))
    await renderPicker()
    await waitFor(() => expect(requestedIds()).toEqual(["held-1", "held-2"]))
    vi.useFakeTimers()
    const highlight = async (key: string) => {
      fireEvent.keyDown(searchBox(), { key })
      await act(() => vi.advanceTimersByTimeAsync(200))
    }
    try {
      for (let step = 1; step < ids.length; step++) await highlight("ArrowDown")
      expect(requestedIds()).toEqual(ids)
      pi.items.mockClear()

      await highlight("Home")
      expect(requestedIds()).toEqual(["held-1", "held-2"])
      pi.items.mockClear()

      await highlight("End")
      expect(requestedIds()).toEqual([])
    } finally {
      vi.useRealTimers()
    }
  })

  it("says why a preview failed and loads it again on Retry", async () => {
    pi.threads = [thread("broken", HOUR)]
    pi.items.mockRejectedValueOnce(new ApiError("Engine unavailable", 503))
    await renderPicker()

    expect(await screen.findByRole("alert")).toHaveTextContent("Engine unavailable")
    const retry = screen.getByRole("button", { name: "Retry" })
    fireEvent.mouseDown(retry)
    fireEvent.click(retry)

    await waitFor(() => expect(requestedIds()).toEqual(["broken", "broken"]))
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(screen.getByRole("dialog", { name: "Agents" })).toBeInTheDocument()
  })

  it("tells a failed session list from an empty one and reads it again on Retry", async () => {
    pi.listFailure = new ApiError("Engine unavailable", 503)
    await renderPicker(vi.fn(), TAB, vi.fn(), 0)

    expect(await screen.findByRole("alert")).toHaveTextContent("Engine unavailable")
    expect(screen.queryByText("No sessions")).not.toBeInTheDocument()

    pi.listFailure = null
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))

    expect(await screen.findByText("No sessions")).toBeInTheDocument()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })
})
