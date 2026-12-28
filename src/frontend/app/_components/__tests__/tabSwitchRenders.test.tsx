// When a restored tab's content mounts, how often the app's chrome mounts, and which tabs a tab switch and a chat save
// re-render: counted on stubs of each piece.
// - Trap: every backend read a tab makes on mount is stubbed in the `@/lib/client/api` mock. One left out reaches a running
//   dev backend, and its answer re-renders every tab in the middle of a count
// - Works with AppShell, TabManager, TabContent and the sidebar
// - Trap: the thread socket is stubbed for the same reason: the sidebar shows the connection state, so each open and drop of a
//   real one commits it once more
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useContext, useEffect } from "react"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { useTab, type Tab } from "@/contexts/TabContext"
import { newChatDraftKey } from "@/features/conversation/composer/useComposerDraft"
import { useBranches } from "@/features/navigation/BranchContext"
import { TabStripContext, type TabStripValue } from "@/features/navigation/tabs"
import type { Resource } from "@/lib/client"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"

const { renders, mounts, openSurfaces, chatBodies, repositories, branching, strip, saved, branchMeta, promptLists } = vi.hoisted(() => ({
  /** Renders by piece; the surface's by tab id. */
  renders: new Map<string, number>(),
  /** Instances mounted now, by piece. */
  mounts: new Map<string, number>(),
  /** Ids of the tabs whose surface is mounted now, in mount order: a remounted one moves to the end. */
  openSurfaces: new Set<string>(),
  /** The chat each tab hands its surface, by tab id. */
  chatBodies: new Map<string, React.ReactElement<{ onBranch?: (qaIndex: number) => Promise<void>; composerNotice?: string }>>(),
  repositories: vi.fn<() => Promise<unknown[]>>(async () => []),
  branching: vi.fn(async () => ({ status: "ok", child_file: "child.json", chat_id: "child" })),
  /** What the tab picker gets from the tab manager. */
  strip: { current: null as TabStripValue | null },
  saved: vi.fn(async () => {}),
  branchMeta: { current: {} as Record<string, unknown> },
  promptLists: vi.fn(async () => [{ slug: "coder", name: "Coder", includes: [] }]),
}))

function bump(counts: Map<string, number>, key: string, by = 1) {
  counts.set(key, (counts.get(key) ?? 0) + by)
}

function useMounted(name: string) {
  useEffect(() => {
    bump(mounts, name)
    return () => bump(mounts, name, -1)
  }, [name])
}

function counted<P extends object>(name: string, Real: (props: P) => React.ReactNode = () => null) {
  return function Counted(props: P) {
    useMounted(name)
    bump(renders, name)
    return <Real {...props} />
  }
}

vi.mock("../WorkspaceSurface", () => ({
  WorkspaceSurface: function CountedSurface({ chatBody }: { chatBody: React.ReactElement<{ onBranch?: (qaIndex: number) => Promise<void> }> }) {
    const { tab } = useTab()
    useMounted("WorkspaceSurface")
    useEffect(() => {
      openSurfaces.add(tab.id)
      return () => { openSurfaces.delete(tab.id) }
    }, [tab.id])
    useEffect(() => { chatBodies.set(tab.id, chatBody) }, [tab.id, chatBody])
    bump(renders, tab.id)
    return null
  },
}))
// The real sidebar, its renders counted by commits of its subtree: a render it causes itself counts too
vi.mock("@/features/navigation/Sidebar", async (importOriginal) => {
  const { Sidebar } = await importOriginal<typeof import("@/features/navigation/Sidebar")>()
  const { Profiler } = await import("react")
  return {
    Sidebar: function CountedSidebar(props: React.ComponentProps<typeof Sidebar>) {
      const branches = useBranches()
      useMounted("Sidebar")
      useEffect(() => bump(renders, "branches"), [branches])
      return <Profiler id="Sidebar" onRender={() => bump(renders, "Sidebar")}><Sidebar {...props} /></Profiler>
    },
  }
})
vi.mock("@/features/settings/SettingsMenu", () => ({
  SettingsMenu: ({ onEditPrompts }: { onEditPrompts: () => void }) => <button onClick={onEditPrompts}>Edit prompts</button>,
}))
vi.mock("@/features/navigation/TabPicker", () => ({
  TabPicker: counted("TabPicker", () => {
    const value = useContext(TabStripContext)
    useEffect(() => { strip.current = value }, [value])
    return null
  }),
}))
vi.mock("@/features/chat/ChatPicker", () => ({ ChatPicker: counted("ChatPicker") }))
vi.mock("@/features/pi/PiSessionPicker", () => ({ PiSessionPicker: counted("PiSessionPicker") }))
vi.mock("@/features/settings/PromptEditor", async (importOriginal) => ({
  PromptEditor: counted("PromptEditor", (await importOriginal<typeof import("@/features/settings/PromptEditor")>()).PromptEditor),
}))
vi.mock("@/components/ui/SaveAsModal", async (importOriginal) => ({
  SaveAsModal: counted("SaveAsModal", (await importOriginal<typeof import("@/components/ui/SaveAsModal")>()).SaveAsModal),
}))
/** The stubbed reads a mount begins: how late they answer, how many did, and those still open, which `flush` waits for. */
const reads = vi.hoisted(() => ({ delayMs: 0, answered: 0, open: new Set<Promise<unknown>>() }))

async function answerRead<T>(value: T): Promise<T> {
  if (reads.delayMs > 0) {
    const delay = new Promise((resolve) => setTimeout(resolve, reads.delayMs))
    reads.open.add(delay)
    await delay
    reads.open.delete(delay)
  }
  reads.answered += 1
  return value
}

// Never opens nor drops
vi.stubGlobal("WebSocket", class { static OPEN = 1; readyState = 0; send() {} close() {} })
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  listChatHistories: () => answerRead({ files: ["a.json", "b.json", "c.json"] }),
  fetchBranchMeta: () => answerRead(branchMeta.current),
  loadChatHistory: () => answerRead({ messages: [] }),
  saveChat: saved,
  createBranch: branching,
  fetchPromptList: promptLists,
  fetchPromptBlocks: async () => ({}),
  fetchPromptRaw: async () => ({ content: "old" }),
  fetchThreads: () => answerRead([]),
  fetchHarnesses: () => answerRead([]),
  fetchPiRepositories: async () => answerRead(await repositories()),
}))
// Only the chat histories load, which a save reads again.
vi.mock("@/hooks/useResource", async (importOriginal) => {
  const { useResourceState, useResourceOnMount } = await importOriginal<typeof import("@/hooks/useResource")>()
  const { historiesResource } = await import("@/lib/client/state/resources")
  return {
    useResourceOnMount,
    useResource: () => undefined,
    useResourceState: (label: string, resource: Resource<unknown>) => useResourceState(label, resource, resource === historiesResource),
    useResourceFamily: () => ({}),
    useQuietResource: () => undefined,
    useQuietResourceFamily: () => ({}),
  }
})
const settings = { tabDefaults: DEFAULT_TAB_CONFIG, ocrModel: "" }
const project = { projects: [], refreshProjects: async () => {} }
const undoDelete = { schedule: () => {}, pending: () => false }
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => settings,
}))
vi.mock("@/contexts/ProjectContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/ProjectContext")>(),
  useProject: () => project,
}))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => undoDelete }))
// Not shown here, and most of what this file would import
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))
vi.mock("@/features/pi/notifications", () => ({ startPiNotifications: () => () => {} }))
vi.mock("@/features/navigation/ProviderUsage", () => ({ ProviderUsagePoll: () => null, ProviderUsage: () => null }))
vi.mock("@/features/editor/ShellTerminal", () => ({ ShellTerminals: () => null }))
vi.mock("@/features/ambient/AmbientBackdrop", () => ({ AmbientBackdrop: () => null }))
vi.mock("@/features/notebook/useKernelShutdown", () => ({ useKernelShutdown: () => {} }))
vi.mock("@/lib/client/state/resources", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/state/resources")>(),
  watchDocumentLists: () => () => {},
}))

vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
const stored = new Map<string, string>()
vi.stubGlobal("localStorage", {
  getItem: (key: string) => stored.get(key) ?? null,
  setItem: (key: string, value: string) => { stored.set(key, value) },
  removeItem: (key: string) => { stored.delete(key) },
})

const { AppShell } = await import("../AppShell")
const { resetResources } = await import("@/lib/client")

const tab = (id: string): Tab => ({ id, chatId: `chat-${id}`, historyFile: `${id}.json`, title: id, config: DEFAULT_TAB_CONFIG, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false })
/** Settle until a whole round passes without an answered read: a commit's effects may begin the next one. */
const flush = async () => {
  let answeredBefore: number
  do {
    answeredBefore = reads.answered
    await act(async () => {
      for (let i = 0; i < 5; i++) await new Promise((resolve) => setTimeout(resolve, 0))
      await Promise.all(reads.open)
    })
  } while (reads.answered !== answeredBefore)
}

const nextTabKey = () => fireEvent.keyDown(document.body, { key: "Tab" })

/** Bring each of the three tabs to the front once, ending on the first. */
async function openEveryTab() {
  for (let i = 0; i < 3; i++) {
    nextTabKey()
    await flush()
  }
}

/** Renders per tab's surface and of the sidebar, and changes of the branch context, while `action` runs and settles. */
async function count(action: () => void): Promise<Record<string, number>> {
  renders.clear()
  await act(async () => action())
  await flush()
  return { a: renders.get("a") ?? 0, b: renders.get("b") ?? 0, c: renders.get("c") ?? 0, sidebar: renders.get("Sidebar") ?? 0, branches: renders.get("branches") ?? 0 }
}

describe("restored tabs", () => {
  const newChat: Tab = { ...tab("c"), historyFile: null, title: "Plans" }
  const start = async () => {
    render(<AppShell />)
    await flush()
  }
  beforeEach(async () => {
    sessionStorage.setItem("gigachad:tabs", JSON.stringify({ tabs: [tab("a"), tab("b"), newChat], activeId: "a" }))
    await start()
  })
  afterEach(cleanup)

  it("mount on their first switch and stay", async () => {
    expect([...openSurfaces]).toEqual(["a"])
    nextTabKey()
    await flush()
    expect([...openSurfaces]).toEqual(["a", "b"])
  })

  it("mount on their first preview and stay", async () => {
    act(() => strip.current!.peek({ id: "c", slot: document.body }))
    await flush()
    expect([...openSurfaces]).toEqual(["a", "c"])
    act(() => strip.current!.peek(null))
    await flush()
    expect([...openSurfaces]).toEqual(["a", "c"])
  })

  it("keep order, title and draft while never opened, across another save and restore", async () => {
    const draftKey = `gigachad:draft:${newChatDraftKey("c")}`
    writeStorageOrMemory(draftKey, "unsent")
    nextTabKey()
    await flush()
    cleanup()
    await start()
    expect(strip.current!.activeTabId).toBe("b")
    expect([...openSurfaces]).toEqual(["b"])
    expect(strip.current!.tabs.map(({ id, title }) => [id, title])).toEqual([["a", "a"], ["b", "b"], ["c", "Plans"]])
    expect(readStorageOrMemory(draftKey)).toBe("unsent")
    writeStorageOrMemory(draftKey, null)
  })
})

it("a draft handed over from another host lands in a new chat that says why it is not in its project", async () => {
  repositories.mockRejectedValueOnce(new Error("disk unplugged"))
  window.history.replaceState(null, "", "/#handoff=1&repo=frogs&text=Count%20them")
  render(<AppShell />)
  await flush()

  const tabId = strip.current!.activeTabId
  expect(readStorageOrMemory(`gigachad:draft:${newChatDraftKey(tabId)}`)).toBe("Count them")
  expect(chatBodies.get(tabId)!.props.composerNotice).toMatch(/frogs.*disk unplugged/)
  cleanup()
})

describe("chrome mounts, tab switch and chat save renders", () => {
  beforeEach(async () => {
    mounts.clear()
    sessionStorage.setItem("gigachad:tabs", JSON.stringify({ tabs: [tab("a"), tab("b"), tab("c")], activeId: "a" }))
    render(<AppShell />)
    await flush()
    await openEveryTab()
  })
  afterEach(() => {
    cleanup()
    branchMeta.current = {}
    reads.delayMs = 0
  })

  it("opens a branch in the tab that asked for it when another tab is in front by then", async () => {
    let answer = () => {}
    branching.mockImplementationOnce(() => new Promise((resolve) => {
      answer = () => resolve({ status: "ok", child_file: "child.json", chat_id: "child" })
    }))
    act(() => { void chatBodies.get("a")!.props.onBranch!(0) })
    await flush()
    nextTabKey()
    await flush()
    expect(strip.current!.activeTabId).toBe("b")

    answer()
    await flush()

    expect(strip.current!.tabs.map((shown) => shown.historyFile)).toEqual(["child.json", "b.json", "c.json"])
    expect(strip.current!.activeTabId).toBe("b")
  })

  // Before the app's chrome every piece mounted 3 times, the sidebar until it joined the chrome.
  // The Save As dialog stays one per tab: it keeps that tab's typed name, and renders nothing while closed
  it("mounts the sidebar and pickers once, the surface and Save As dialog once per opened tab", () => {
    expect(Object.fromEntries(mounts)).toEqual({
      Sidebar: 1, TabPicker: 1, ChatPicker: 1, PiSessionPicker: 1, SaveAsModal: 3, WorkspaceSurface: 3,
    })
  })

  // Before the split branch contexts and the memoized TabContent: a switch rendered { a: 2, b: 2, c: 1 }, a save { a: 1, b: 1, c: 1 }
  // The one sidebar renders once for the tab in front. While the tab in front pushed its chat into the branch context,
  // a switch changed that context once ({ sidebar: 2, branches: 1 }), twice when a question was revealed. While a failed
  // quiet read retried by turning off for one commit, the real sidebar committed 3 times per switch
  it("a switch renders the two tabs it swaps, nothing else", async () => {
    expect(await count(nextTabKey)).toEqual({ a: 1, b: 1, c: 0, sidebar: 1, branches: 0 })
  })

  // The sidebar shows the refreshed history list
  it("a save renders no tab", async () => {
    branchMeta.current = { "a.json": { chat_id: "chat-a", parent_id: null } }
    expect(await count(() => fireEvent.keyDown(window, { key: "s", altKey: true }))).toEqual({ a: 0, b: 0, c: 0, sidebar: 1, branches: 1 })
    expect(saved).toHaveBeenCalled()
  })

  it("a save renders no tab and the sidebar once, also when the reads begun by the mount answer late", async () => {
    cleanup()
    resetResources()
    reads.delayMs = 50
    render(<AppShell />)
    await flush()
    branchMeta.current = { "a.json": { chat_id: "chat-a", parent_id: null } }
    expect(await count(() => fireEvent.keyDown(window, { key: "s", altKey: true }))).toEqual({ a: 0, b: 0, c: 0, sidebar: 1, branches: 1 })
  })
})

/** The Save As dialog belongs to the tab that opened it; the prompt editor, opened from the sidebar, is one window over every tab. */
describe("dialogs across a tab switch", () => {
  beforeEach(async () => {
    localStorage.setItem("sidebar-collapsed", "false")
    const untitled = (id: string) => ({ ...tab(id), historyFile: null })
    sessionStorage.setItem("gigachad:tabs", JSON.stringify({ tabs: [untitled("a"), untitled("b")], activeId: "a" }))
    render(<AppShell />)
    await flush()
  })
  afterEach(() => {
    cleanup()
    localStorage.removeItem("sidebar-collapsed")
    saved.mockReset()
    promptLists.mockClear()
  })

  const switchTab = async (back = false) => {
    fireEvent.keyDown(document.body, { key: "Tab", shiftKey: back })
    await flush()
  }
  const saveAs = async () => {
    fireEvent.keyDown(window, { key: "s", altKey: true })
    await flush()
  }
  const nameField = () => screen.getByRole<HTMLInputElement>("textbox", { name: "Save Chat" })
  const type = (value: string) => fireEvent.change(nameField(), { target: { value } })

  it("keeps the name typed in a tab's dialog when the tab returns", async () => {
    await saveAs()
    type("Notes")
    await switchTab()
    await switchTab(true)
    expect(nameField().value).toBe("Notes")
  })

  it("leaves a tab's dialog open when another tab opens its own", async () => {
    await saveAs()
    type("Notes")
    await switchTab()
    await saveAs()
    type("Other")
    await switchTab(true)
    expect(nameField().value).toBe("Notes")
  })

  it("leaves another tab's dialog open when a tab's save resolves", async () => {
    let release = () => {}
    saved.mockImplementationOnce(() => new Promise<void>((resolve) => { release = resolve }))
    await saveAs()
    type("Notes")
    fireEvent.submit(nameField().form!)
    await switchTab()
    await saveAs()
    type("Other")
    await act(async () => release())
    // Past the dialog's exit animation
    await act(() => new Promise((resolve) => setTimeout(resolve, 300)))
    expect(nameField().value).toBe("Other")
  })

  it("keeps the prompt editor's draft over the other tab without reading its lists again", async () => {
    fireEvent.click(screen.getByRole("button", { name: "Edit prompts" }))
    fireEvent.click(await screen.findByText("Coder"))
    fireEvent.change(await screen.findByPlaceholderText("Write your prompt..."), { target: { value: "draft" } })
    await switchTab()
    expect(screen.getByPlaceholderText<HTMLTextAreaElement>("Write your prompt...").value).toBe("draft")
    expect(promptLists).toHaveBeenCalledTimes(1)
    // Mounted on its first open, once for every tab
    expect(mounts.get("PromptEditor")).toBe(1)
  })
})
