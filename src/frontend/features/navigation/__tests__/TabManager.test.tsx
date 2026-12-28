// Tests the tab manager: which tab shows what, and what opening, closing and reloading do to the open tabs.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { createRef, StrictMode, useContext } from "react"
import { act, cleanup, render } from "@testing-library/react"
import { TabManager, type TabManagerHandle } from "@/features/navigation/TabManager"
import { TabStripContext, filesOfTabs, nextTab, type TabStripValue } from "@/features/navigation/tabs"
import { showingItem, tabSurface, useTab, type Tab, type TabContextValue, type WorkspaceItem } from "@/contexts/TabContext"
import { PUT_AWAY, closeView, dockView, floatOwnView, openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { announceFileRemoval, liveThread, onFileClosed } from "@/lib/client"
import { MAIN_OPENED_EVENT } from "@/lib/findInPage"
import { cancelInteraction, interactionPainted, startInteraction } from "@/lib/perf"

vi.mock("@/lib/client/streams/changes", () => ({ subscribeToChanges: () => () => {} }))
vi.mock("@/lib/perf", () => ({ startInteraction: vi.fn(), interactionPainted: vi.fn(), cancelInteraction: vi.fn() }))

const doc: WorkspaceItem = { kind: "document", path: "/work/a.md", projectSlug: null }
const NOTEBOOK = "/work/a.ipynb"
const tabShowing = (item: WorkspaceItem): Tab => ({ ...nextTab(), ...showingItem(item) })
const notebookTab = (path = NOTEBOOK) => tabShowing({ kind: "document", path, projectSlug: null })

afterEach(cleanup)

describe("a file closed in its tab", () => {
  function mount() {
    const manager = createRef<TabManagerHandle>()
    const probe: { tab?: TabContextValue } = {}
    function Probe() {
      const tab = useTab()
      if (tab.isActive) probe.tab = tab
      return null
    }
    render(<TabManager ref={manager}><Probe /></TabManager>)
    return { manager, probe }
  }

  it.each([
    ["closed", () => {}],
    ["closed and deleted", () => announceFileRemoval(doc.path)],
  ])("puts an unsaved chat back into its project once another project's file over it is %s", (_case, afterwards) => {
    const { manager, probe } = mount()
    act(() => manager.current!.openTab({ ...nextTab(), projectSlug: "a" }))
    act(() => manager.current!.showItem({ ...doc, projectSlug: "b" }))
    expect(probe.tab!.tab.projectSlug).toBe("b")
    act(() => probe.tab!.hideItem())
    act(afterwards)
    expect(probe.tab!.tab.projectSlug).toBe("a")
  })

  it("puts an unsaved chat back into its project once the item over it is dropped", () => {
    const { manager, probe } = mount()
    act(() => manager.current!.openTab({ ...nextTab(), projectSlug: "a" }))
    act(() => manager.current!.showItem({ ...doc, projectSlug: "b" }))
    act(() => probe.tab!.dropItem())
    expect(probe.tab!.tab.projectSlug).toBe("a")
  })

  it("reopens a closed file in its tab", () => {
    const { manager, probe } = mount()
    act(() => manager.current!.showItem(doc))
    act(() => probe.tab!.hideItem())
    expect(tabSurface(probe.tab!.tab)).toBe("chat")
    act(() => manager.current!.showItem(doc))
    expect(tabSurface(probe.tab!.tab)).toBe("document")
    expect(manager.current!.getTabs()).toHaveLength(1)
  })

  it("reopens a closed file in its tab from another tab", () => {
    const { manager, probe } = mount()
    act(() => manager.current!.showItem(doc))
    const first = probe.tab!.tab.id
    act(() => probe.tab!.hideItem())
    act(() => manager.current!.openTab(nextTab()))
    act(() => manager.current!.showItem(doc))
    expect(probe.tab!.tab.id).toBe(first)
    expect(tabSurface(probe.tab!.tab)).toBe("document")
    expect(manager.current!.getTabs()).toHaveLength(2)
  })

  it("deleting a hidden file keeps the tab", () => {
    const { manager, probe } = mount()
    const closed = vi.fn()
    const off = onFileClosed(closed)
    act(() => manager.current!.showItem(doc))
    const id = probe.tab!.tab.id
    act(() => probe.tab!.hideItem())
    act(() => announceFileRemoval(doc.path))
    off()
    expect(manager.current!.getTabs()).toHaveLength(1)
    expect(probe.tab!.tab).toMatchObject({ id, workspaceItem: null })
    expect(closed).toHaveBeenCalledWith(doc.path)
  })

  it("deleting a shown file closes the tab", () => {
    const { manager, probe } = mount()
    act(() => manager.current!.showItem(doc))
    const id = probe.tab!.tab.id
    act(() => announceFileRemoval(doc.path))
    expect(manager.current!.getTabs()).toHaveLength(1)
    expect(probe.tab!.tab.id).not.toBe(id)
  })
})

describe("what waits for the restored tabs", () => {
  const saved = [notebookTab(), nextTab()]

  it.each<[string, Tab[]]>([["stored tabs", saved], ["no stored tabs", []]])("runs once and acts on them, with %s", (_case, stored) => {
    sessionStorage.clear()
    if (stored.length > 0) sessionStorage.setItem("gigachad:tabs", JSON.stringify({ tabs: stored, activeId: stored[1].id }))
    const manager = createRef<TabManagerHandle>()
    const idsWhenRestored: string[][] = []
    const onTabsRestored = () => {
      idsWhenRestored.push(manager.current!.getTabs().map(({ id }) => id))
      manager.current!.showItem(doc)
    }
    const tabManager = () => <StrictMode><TabManager ref={manager} onTabsRestored={onTabsRestored}>{null}</TabManager></StrictMode>
    const { rerender } = render(tabManager())
    rerender(tabManager())
    const tabs = manager.current!.getTabs()
    expect(idsWhenRestored).toEqual([tabs.map(({ id }) => id)])
    if (stored.length > 0) expect(tabs.map(({ id }) => id)).toEqual(stored.map(({ id }) => id))
    expect(tabs.filter(({ workspaceItem }) => workspaceItem?.path === doc.path)).toHaveLength(1)
    expect(tabs.at(-1)!.workspaceItem).toEqual(doc)
  })
})

describe("the open tabs", () => {
  it("come back after a reload with the same one in front", () => {
    sessionStorage.clear()
    const manager = createRef<TabManagerHandle>()
    let strip!: TabStripValue
    function Probe() {
      strip = useContext(TabStripContext)!
      return null
    }
    const view = render(<TabManager ref={manager}><Probe /></TabManager>)
    const [first, second, third] = [nextTab(), nextTab(), nextTab()]
    act(() => [first, second, third].forEach((tab) => manager.current!.openTab(tab)))
    act(() => manager.current!.switchToTab(first.id))
    act(() => strip.close(second.id))
    const openIds = manager.current!.getTabs().map(({ id }) => id)
    expect(openIds.slice(-2)).toEqual([first.id, third.id])
    view.unmount()

    render(<TabManager ref={manager}><Probe /></TabManager>)

    expect(strip.tabs.map(({ id }) => id)).toEqual(openIds)
    expect(strip.activeTabId).toBe(first.id)
    sessionStorage.clear()
  })
})

describe("files closed by tabs", () => {
  function mount() {
    const manager = createRef<TabManagerHandle>()
    const closed: string[] = []
    const stop = onFileClosed((path) => closed.push(path))
    let strip!: TabStripValue
    function Probe() {
      strip = useContext(TabStripContext)!
      return null
    }
    render(<TabManager ref={manager}><Probe /></TabManager>)
    return { manager, closed, stop, close: (id: string) => act(() => strip.close(id)) }
  }

  it("announces a file when the last tab holding it closes", () => {
    const { manager, closed, stop, close } = mount()
    const first = notebookTab()
    const second = notebookTab()
    act(() => { manager.current!.openTab(first); manager.current!.openTab(second) })
    close(first.id)
    expect(closed).toEqual([])
    close(second.id)
    expect(closed).toEqual([NOTEBOOK])
    stop()
  })

  it("reports a tab closed by hand, not one that goes with its deleted file", () => {
    const manager = createRef<TabManagerHandle>()
    const onCloseTab = vi.fn()
    let strip!: TabStripValue
    function Probe() {
      strip = useContext(TabStripContext)!
      return null
    }
    render(<TabManager ref={manager} onCloseTab={onCloseTab}><Probe /></TabManager>)
    const byHand = notebookTab()
    act(() => { manager.current!.openTab(byHand); manager.current!.openTab(tabShowing(doc)) })
    act(() => announceFileRemoval(doc.path))
    act(() => strip.close(byHand.id))
    expect(onCloseTab.mock.calls).toEqual([[byHand.id]])
  })

  it("announces the file a tab leaves for another item, not the one it keeps", () => {
    const { manager, closed, stop } = mount()
    const tab = notebookTab()
    act(() => manager.current!.openTab(tab))
    act(() => manager.current!.switchToTab(tab.id))
    act(() => manager.current!.showItem({ kind: "document", path: "/work/b.ipynb", projectSlug: null }))
    expect(closed).toEqual([NOTEBOOK])
    stop()
  })

  it("announces the old path of a renamed file, which the backend moved the kernel away from", () => {
    const { manager, closed, stop } = mount()
    act(() => manager.current!.openTab(notebookTab()))
    act(() => manager.current!.relocateDocument(NOTEBOOK, "/work/renamed.ipynb"))
    expect(closed).toEqual([NOTEBOOK])
    expect([...filesOfTabs(manager.current!.getTabs())]).toEqual(["/work/renamed.ipynb"])
    stop()
  })
})

describe("chrome", () => {
  it("sees the tab in front and acts on it alone, also after that tab opened another chat", () => {
    const manager = createRef<TabManagerHandle>()
    let front!: TabContextValue
    function Probe() {
      front = useTab()
      return null
    }
    sessionStorage.clear()
    render(<TabManager ref={manager} chrome={(stack) => <><Probe />{stack}</>}>{null}</TabManager>)
    const [first] = manager.current!.getTabs()
    const second = nextTab()
    act(() => manager.current!.openTab(second))
    expect(front.tab.id).toBe(second.id)
    act(() => manager.current!.switchToTab(first.id))
    expect(front.tab.id).toBe(first.id)
    act(() => manager.current!.showChat("p/a.json"))
    act(() => front.updateConfig({ selectedModel: "probe" }))
    const configs = manager.current!.getTabs().map((tab) => tab.config.selectedModel)
    expect(configs).toEqual(["probe", second.config.selectedModel])
    expect(front.tab.historyFile).toBe("p/a.json")
  })

  it("resets the tab's tools when it opens another chat, not when the same chat shows again", () => {
    const manager = createRef<TabManagerHandle>()
    sessionStorage.clear()
    render(<TabManager ref={manager}>{null}</TabManager>)
    act(() => manager.current!.openTab({ ...nextTab({ tools: ["web_search"] }), historyFile: "p/a.json" }))
    const chosen = manager.current!.getTabs()[1].id
    act(() => manager.current!.showChat("p/a.json", chosen))
    expect(manager.current!.getTabs()[1].config.tools).toEqual(["web_search"])
    act(() => manager.current!.showChat("p/b.json", chosen))
    expect(manager.current!.getTabs()[1].config.tools).toBeNull()
  })
})

describe("a document opened from an agent's chat", () => {
  const thread: WorkspaceItem = { kind: "pi", path: "repo", projectSlug: null, pi: { threadId: "t1", repo: "/repo" } }
  const tex: WorkspaceItem = { kind: "workbench", path: "/repo/talk/main.tex", projectSlug: null }
  const mount = () => {
    const manager = createRef<TabManagerHandle>()
    render(<TabManager ref={manager}><span /></TabManager>)
    return manager
  }

  it.each([["knows the chat that opened it", { ...tex, fromThread: "t1" }], ["knows no chat when opened from elsewhere", tex]])("opens in a tab of its own that %s", (_case, item) => {
    const manager = mount()
    act(() => manager.current!.showItem(thread))
    act(() => manager.current!.showItem(item))
    const [chat, document] = manager.current!.getTabs()
    expect(chat.workspaceItem).toEqual(thread)
    expect(document.workspaceItem).toEqual(item)
    expect(document.openedFrom).toBe(chat.id)
  })

  it("takes the tab where no agent's chat shows", () => {
    const manager = mount()
    act(() => manager.current!.showItem(tex))
    expect(manager.current!.getTabs().map((tab) => tab.workspaceItem)).toEqual([tex])
  })

  it("gets the chat it is snapped beside", () => {
    const manager = mount()
    act(() => manager.current!.showItem(thread))
    act(() => manager.current!.showItem(tex))
    const [chat, document] = manager.current!.getTabs()
    act(() => manager.current!.switchToTab(chat.id))
    act(() => manager.current!.attachDocument(document.id))
    expect(manager.current!.getTabs()[1].workspaceItem).toEqual({ ...tex, chat: { sessionId: "t1" } })
  })

  it("keeps its chat when it is snapped into its own tab or beside something else than an agent's chat", () => {
    const manager = mount()
    act(() => manager.current!.showItem(tex))
    const document = manager.current!.getTabs()[0].id
    act(() => manager.current!.attachDocument(document))
    act(() => manager.current!.openTab(nextTab()))
    act(() => manager.current!.attachDocument(document))
    expect(manager.current!.getTabs()[0].workspaceItem).toEqual(tex)
  })
})

describe("performance records", () => {
  const thread = (threadId: string): WorkspaceItem => ({ kind: "pi", path: "repo", projectSlug: null, pi: { threadId, repo: "/repo" } })
  const board: WorkspaceItem = { kind: "factory", path: "/repo", projectSlug: null }
  const started = () => vi.mocked(startInteraction).mock.calls.map(([name, options]) => [name, options?.key])

  function mount() {
    const manager = createRef<TabManagerHandle>()
    let front!: TabContextValue
    function Probe() {
      front = useTab()
      return null
    }
    render(<TabManager ref={manager} chrome={(stack) => <><Probe />{stack}</>}>{null}</TabManager>)
    vi.clearAllMocks()
    return { manager, front: () => front }
  }

  beforeEach(() => {
    sessionStorage.clear()
    vi.clearAllMocks()
    const { store } = liveThread("loaded")
    store.set({ ...store.get(), isLoaded: true })
  })

  it.each<[string, (manager: TabManagerHandle) => void, [string, string | undefined]]>([
    ["a loaded thread", (manager) => manager.showItem(thread("loaded")), ["return_session", "loaded"]],
    ["an unloaded thread", (manager) => manager.showItem(thread("unloaded")), ["open_session", "unloaded"]],
    ["a thread in a new tab", (manager) => manager.openTab(tabShowing(thread("unloaded"))), ["open_session", "unloaded"]],
    ["a chat", (manager) => manager.showChat("p/a.json"), ["open_chat", "p/a.json"]],
    ["a file", (manager) => manager.showItem(doc), ["open_file", doc.path]],
    ["a task board", (manager) => manager.showItem(board), ["open_board", undefined]],
  ])("start for %s that is picked", (_case, pick, expected) => {
    const { manager } = mount()
    act(() => pick(manager.current!))
    expect(started()).toEqual([expected])
  })

  it("start for a session that replaces another inside the tab in front", () => {
    const { manager, front } = mount()
    act(() => manager.current!.showItem(thread("unloaded")))
    vi.clearAllMocks()
    act(() => front().setWorkspaceItem(thread("loaded")))
    expect(started()).toEqual([["return_session", "loaded"]])
  })

  it("start open_diff for a folder diff opened in a tab, and cancel it when something else opens", () => {
    const { manager } = mount()
    act(() => manager.current!.showItem({ kind: "diff", path: "/repo", projectSlug: null }))
    expect(started()).toEqual([["open_diff", undefined]])
    vi.clearAllMocks()
    act(() => manager.current!.showItem(doc))
    expect(vi.mocked(cancelInteraction).mock.calls.map(([name]) => name)).toContain("open_diff")
  })

  it("start nothing when what is in front is picked again", () => {
    const { manager } = mount()
    act(() => manager.current!.showItem(doc))
    vi.clearAllMocks()
    act(() => manager.current!.showItem(doc))
    expect(started()).toEqual([])
  })

  it("time a switch to a tab until it is shown, and the session it holds", () => {
    const { manager } = mount()
    const session = tabShowing(thread("loaded"))
    act(() => manager.current!.openTab(session))
    act(() => manager.current!.openTab(tabShowing(doc)))
    vi.clearAllMocks()
    act(() => manager.current!.showItem(thread("loaded")))
    expect(started()).toEqual([["switch_tab", session.id], ["return_session", "loaded"]])
    expect(vi.mocked(interactionPainted).mock.calls).toEqual([["switch_tab", "shown", { key: session.id }]])
  })

  it("start nothing for restored tabs", () => {
    const saved = tabShowing(thread("unloaded"))
    sessionStorage.setItem("gigachad:tabs", JSON.stringify({ tabs: [saved], activeId: saved.id }))
    const manager = createRef<TabManagerHandle>()
    render(<TabManager ref={manager}>{null}</TabManager>)
    expect(manager.current!.getTabs().map(({ id }) => id)).toEqual([saved.id])
    expect(started()).toEqual([])
  })

  it("start nothing when a deleted file takes its tab along", () => {
    const { manager } = mount()
    const session = tabShowing(thread("loaded"))
    act(() => manager.current!.openTab(session))
    act(() => manager.current!.openTab(tabShowing(doc)))
    vi.clearAllMocks()
    act(() => announceFileRemoval(doc.path))
    expect(manager.current!.getTabs().at(-1)!.id).toBe(session.id)
    expect(started()).toEqual([])
  })
})

describe("a workbench whose document left the tab", () => {
  const note: WorkspaceItem = { kind: "workbench", path: "/repo/note.md", projectSlug: null }
  const slide: WorkspaceItem = { kind: "workbench", path: "/repo/talk/main.tex", projectSlug: null, texFolder: "/repo/talk" }
  afterEach(() => openViews.set([]))

  function mountWith(item: WorkspaceItem) {
    const manager = createRef<TabManagerHandle>()
    render(<TabManager ref={manager}>{null}</TabManager>)
    act(() => manager.current!.openTab(tabShowing(item)))
    const owner = manager.current!.getTabs().at(-1)!.id
    return { manager, view: floatOwnView("workbench", owner, { path: item.path, projectSlug: null }) }
  }

  it.each([["a Markdown file", note, note], ["a LaTeX file", slide, slide], ["another file of the LaTeX project", slide, { ...slide, path: "/repo/talk/intro.tex" }]])("shows in its tab again when %s is opened after its window was closed", (_case, item, opened) => {
    const { manager, view } = mountWith(item)
    const count = manager.current!.getTabs().length
    act(() => closeView(view))
    expect(openViews.get()).toMatchObject([{ id: view, dockedIn: PUT_AWAY }])
    act(() => manager.current!.showItem(opened))
    expect(openViews.get()).toEqual([])
    expect(manager.current!.getTabs()).toHaveLength(count)
  })

  it("stays in its panel when the file is opened while it shows there", () => {
    const { manager, view } = mountWith(note)
    act(() => dockView(view, SIDEBAR_DOCK))
    act(() => manager.current!.showItem(note))
    expect(openViews.get()).toMatchObject([{ id: view, dockedIn: SIDEBAR_DOCK }])
  })
})

describe("the find bar's return to the main area", () => {
  it("follows what the user opens, not a first save, a rename or a new thread's id", () => {
    const manager = createRef<TabManagerHandle>()
    const probe: { tab?: TabContextValue } = {}
    function Probe() {
      const tab = useTab()
      if (tab.isActive) probe.tab = tab
      return null
    }
    const opened = vi.fn()
    window.addEventListener(MAIN_OPENED_EVENT, opened)
    render(<TabManager ref={manager}><Probe /></TabManager>)
    act(() => probe.tab!.setHistoryFile("chat.json"))
    expect(opened).not.toHaveBeenCalled()
    act(() => manager.current!.showItem(doc))
    expect(opened).toHaveBeenCalledTimes(1)
    act(() => manager.current!.relocateDocument(doc.path, "/work/b.md"))
    expect(opened).toHaveBeenCalledTimes(1)
    // Also what is in front already
    act(() => manager.current!.showItem({ ...doc, path: "/work/b.md" }))
    expect(opened).toHaveBeenCalledTimes(2)
    const launcher: WorkspaceItem = { kind: "pi", path: "repo", projectSlug: null, pi: { threadId: null, repo: "/repo" } }
    act(() => probe.tab!.setWorkspaceItem(launcher))
    expect(opened).toHaveBeenCalledTimes(3)
    act(() => probe.tab!.setWorkspaceItem({ ...launcher, pi: { threadId: "t1", repo: "/repo" } }))
    expect(opened).toHaveBeenCalledTimes(3)
    window.removeEventListener(MAIN_OPENED_EVENT, opened)
  })
})
