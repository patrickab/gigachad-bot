// The page of a factory entry follows its view's path without losing what is typed in it; the overview is slim only in the sidebar.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

vi.mock("../ThreadItemPage", () => ({
  ThreadItemPage: ({ item, onSelectTab, onShowDecision }: { item: { itemId: string; tab: string }; onSelectTab: (tab: string) => void; onShowDecision: (decisionId: string) => void }) => <>
    <p>{item.itemId} {item.tab}</p>
    <input aria-label="Answer" />
    <button type="button" onClick={() => onSelectTab("spec-b")}>B</button>
    <button type="button" onClick={() => onShowDecision("decision-1")}>Open question</button>
  </>,
}))
vi.mock("@/features/threads/sessionCheckouts", async (importOriginal) => ({
  ...await importOriginal<object>(),
  usePiRepositories: () => [{ name: "a", path: "/git/a", worktrees_path: "/worktrees/a" }],
}))
vi.mock("@/features/factory/panel/FactorySidebar", async () => {
  const { useContext } = await import("react")
  const { SlimTreeContext } = await import("@/features/factory/panel/PlanTree")
  return { FactorySidebar: () => <p>{useContext(SlimTreeContext) ? "slim trees" : "trees with figures"}</p> }
})

import { rightPanel } from "@/components/ui/center"
import { frontTab, showContent, showStage } from "@/components/ui/snap-view/content"
import { SnapContentLayer, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { viewTabItem } from "@/components/ui/snap-view/defineSnapView"
import { closeView, dockView, floatView, openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { dockInSidebar, leaveMode, modeRepo, openSidebarTool, toggleMode } from "@/components/ui/snap-view/sidebarTools"
import { frontThread } from "../../frontThread"
import { shownOverviews, showOverview } from "../../session-page/shownOverviews"
import { itemPath, parseItemPath } from "../factoryPaths"
import { sessionWorkView, showSessionWork } from "../../session-page/snapSessionLog"
import { enterFromOverview, factoryItemView, factoryView, followPickedSession, pressSessionInFront } from "../snapFactoryView"

afterEach(() => {
  cleanup()
  for (const { id } of openViews.get()) closeView(id)
  frontTab.set(null)
  frontThread.set(null)
})

it("keeps in the path whether a page shows the plan at work or its details", () => {
  const viewAfter = (view: "work" | "details") =>
    parseItemPath(itemPath({ brainstormRef: { repo: "/git/a", store: "/git/a" }, threadId: "t" }, { documentId: "plan", tab: "spec-a", view })).view
  expect([viewAfter("work"), viewAfter("details")]).toEqual(["work", "details"])
})

it("opens a specification again after the page switched to another, and keeps a half-typed answer", async () => {
  frontTab.set("tab-a")
  const open = (documentId: string, tab: string) => showContent(factoryItemView, { path: itemPath({ brainstormRef: { repo: "/git/a", store: "/git/a" }, threadId: "t" }, { documentId, tab }) })
  const id = open("plan", "spec-a")
  render(<><SnapSlot id={id} /><SnapContentLayer /></>)
  const answer = await screen.findByLabelText("Answer") as HTMLInputElement
  fireEvent.change(answer, { target: { value: "half" } })
  fireEvent.click(screen.getByText("B"))
  expect(screen.getByText("plan spec-b")).toBeTruthy()
  expect(parseItemPath(openViews.get()[0].path).tab).toBe("spec-b")
  act(() => void open("plan", "spec-a"))
  expect(screen.getByText("plan spec-a")).toBeTruthy()
  expect(screen.getByLabelText("Answer")).toBe(answer)
  expect(answer.value).toBe("half")
  act(() => void open("other", "spec-a"))
  expect((screen.getByLabelText("Answer") as HTMLInputElement).value).toBe("")
})

it("shows the overview's trees without figures in the sidebar, and with them once taken out as a window", async () => {
  frontThread.set({ tabId: "tab-a", threadId: null, repo: "/git/a" } as NonNullable<ReturnType<typeof frontThread.get>>)
  toggleMode(factoryView, { repo: "/git/a" })
  const [{ id }] = openViews.get()
  render(<><SnapSlot id={id} /><SnapContentLayer /></>)
  expect(await screen.findByText("slim trees")).toBeTruthy()
  act(() => floatView(id))
  expect(screen.getByText("trees with figures")).toBeTruthy()
})

it("keeps the plans of its project once taken out as a window or a tab, whichever session is in front", async () => {
  const showUnstartedChat = (tabId: string, repo: string) => {
    frontThread.set({ tabId, threadId: null, repo, isFactorySession: false } as NonNullable<ReturnType<typeof frontThread.get>>)
    frontTab.set(tabId)
  }
  showUnstartedChat("tab-a", "/git/a")
  toggleMode(factoryView, { repo: "/git/a", isOfRepo: true })
  const [{ id }] = openViews.get()
  render(<><SnapSlot id={id} /><SnapContentLayer /></>)
  act(() => floatView(id))
  act(() => showUnstartedChat("tab-b", "/git/b"))
  act(() => showUnstartedChat("tab-a", "/git/a"))
  expect(await screen.findByText("trees with figures")).toBeTruthy()
  const factory = openViews.get().find((view) => view.kind === factoryView.kind)!
  expect(viewTabItem(factoryView, factory)?.viewRepo).toBe("/git/a")
})

it("shows another project's plans in its window when that project's button is pressed, and closes with its own", () => {
  toggleMode(factoryView, { repo: "/git/a", isOfRepo: true })
  floatView(openViews.get()[0].id)
  toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
  expect(openViews.get().map(({ repo, dockedIn }) => [repo, dockedIn])).toEqual([["/git/b", null]])
  toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
  expect(openViews.get()).toEqual([])
})

describe("a project's factory moved out of the sidebar of its tab", () => {
  const showSessionWithoutFactory = (tabId: string) => {
    frontThread.set({ tabId, threadId: tabId, repo: "/git/c", isFactorySession: false } as NonNullable<ReturnType<typeof frontThread.get>>)
    frontTab.set(tabId)
  }
  const factories = () => openViews.get().filter(({ kind }) => kind === factoryView.kind).map(({ dockedIn, repo }) => [dockedIn, repo])

  beforeEach(() => {
    showSessionWithoutFactory("moved-a")
    toggleMode(factoryView, { repo: "/git/a", isOfRepo: true })
  })

  it("stays open beside any session once moved back into the sidebar of another tab", () => {
    const [{ id }] = openViews.get().filter(({ kind }) => kind === factoryView.kind)
    floatView(id)
    showSessionWithoutFactory("moved-b")
    dockInSidebar(id)
    expect(modeRepo(factoryView.kind)).toBe("/git/a")
    showSessionWithoutFactory("moved-c")
    expect(factories()).toEqual([[SIDEBAR_DOCK, "/git/a"]])
  })

  it("comes back to its tab with the project it was switched to as a window", () => {
    const [{ id }] = openViews.get().filter(({ kind }) => kind === factoryView.kind)
    floatView(id)
    toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
    dockInSidebar(id)
    showSessionWithoutFactory("moved-b")
    showSessionWithoutFactory("moved-a")
    expect(factories()).toEqual([[SIDEBAR_DOCK, "/git/b"]])
  })

  it("comes to the sidebar in front for another project's button when it lies in a side panel", () => {
    const [{ id }] = openViews.get().filter(({ kind }) => kind === factoryView.kind)
    dockView(id, "moved-a")
    showSessionWithoutFactory("moved-b")
    toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
    expect(factories()).toEqual([[SIDEBAR_DOCK, "/git/b"]])
  })

  it("keeps its project when a decision is shown from a plan page", () => {
    const [{ id }] = openViews.get().filter(({ kind }) => kind === factoryView.kind)
    dockView(id, "moved-a")
    openSidebarTool(factoryView, "decision-1")
    expect(factories()).toEqual([[SIDEBAR_DOCK, "/git/a"]])
  })
})

it.each([
  { name: "in the project's factory beside a session without factory work", isFactorySession: false, threadId: "t", repo: "/git/a" },
  { name: "in the project's factory beside another session", isFactorySession: true, threadId: "other", repo: "/git/a" },
  { name: "in the session's own factory beside the plan's session", isFactorySession: true, threadId: "t", repo: null },
])("shows the open question of a plan page $name", async ({ isFactorySession, threadId, repo }) => {
  frontThread.set({ tabId: "tab-a", threadId, repo: "/git/c", isFactorySession } as NonNullable<ReturnType<typeof frontThread.get>>)
  frontTab.set("tab-a")
  const id = showContent(factoryItemView, { path: itemPath({ brainstormRef: { repo: "/worktrees/a/slot-1", store: "/git/a" }, threadId: "t" }, { documentId: "plan", tab: "spec-a" }) })
  render(<><SnapSlot id={id} /><SnapContentLayer /></>)
  fireEvent.click(await screen.findByText("Open question"))
  expect(openViews.get().filter(({ kind }) => kind === factoryView.kind)).toMatchObject([{ dockedIn: SIDEBAR_DOCK, path: "decision-1", repo }])
})

it("steps out as Escape does when the session in front is pressed again: first its plan, then the factory", () => {
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  const shownKinds = () => openViews.get().map(({ kind }) => kind).sort()
  pressSessionInFront("t", "/git/a")
  const factoryAndWork = shownKinds()
  expect(factoryAndWork).toHaveLength(2)
  showContent(factoryItemView, { path: itemPath({ brainstormRef: { repo: "/git/a", store: "/git/a" }, threadId: "t" }, { documentId: "plan", tab: "spec-a" }) })
  pressSessionInFront("t", "/git/a")
  expect(shownKinds()).toEqual(factoryAndWork)
  pressSessionInFront("t", "/git/a")
  expect(shownKinds()).toEqual([])
})

it("shows the session's factory when that of another project is open, and steps out of its own opened by project", () => {
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a-worktrees/x", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  const isFactoryOpen = () => openViews.get().some(({ kind }) => kind === factoryView.kind)
  toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
  pressSessionInFront("t", "/git/a")
  expect([isFactoryOpen(), modeRepo(factoryView.kind)]).toEqual([true, null])
  pressSessionInFront("t", "/git/a")
  expect(isFactoryOpen()).toBe(false)

  toggleMode(factoryView, { repo: "/git/a", isOfRepo: true })
  pressSessionInFront("t", "/git/a")
  expect(isFactoryOpen()).toBe(false)
})

it("a press on the session in front goes from its overview to the chat with its factory, then to the chat alone", () => {
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  const isFactoryOpen = () => openViews.get().some(({ kind }) => kind === factoryView.kind)
  showOverview("t")
  pressSessionInFront("t", "/git/a")
  expect([shownOverviews.get().t, isFactoryOpen()]).toEqual([undefined, true])
  pressSessionInFront("t", "/git/a")
  expect(isFactoryOpen()).toBe(false)
})

it("a press on an overview below a graph closes the graph and shows the chat with its factory", () => {
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  pressSessionInFront("t", "/git/a")
  showOverview("t")
  showStage(factoryItemView, { path: "", title: "All plans" })
  pressSessionInFront("t", "/git/a")
  expect(shownOverviews.get().t).toBeUndefined()
  expect(openViews.get().some((view) => view.isStage)).toBe(false)
  expect(openViews.get().some(({ kind }) => kind === factoryView.kind)).toBe(true)
})

it("a press on an overview shown with its factory open keeps the factory", () => {
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  pressSessionInFront("t", "/git/a")
  showOverview("t")
  pressSessionInFront("t", "/git/a")
  expect(shownOverviews.get().t).toBeUndefined()
  expect(openViews.get().some(({ kind }) => kind === factoryView.kind)).toBe(true)
})

describe("a session without factory work", () => {
  const collapse = vi.fn()
  const shownKinds = () => openViews.get().map(({ kind }) => kind)

  beforeEach(() => {
    collapse.mockClear()
    frontTab.set("tab-a")
    frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: false } as NonNullable<ReturnType<typeof frontThread.get>>)
    rightPanel.set({ isCovering: false, setCovering: () => {}, isOwnerShown: false, isCentered: false, isBarless: false, collapse })
  })
  afterEach(() => rightPanel.set(null))

  it("shows its work without the factory when pressed, then its chat alone", () => {
    showOverview("t")
    pressSessionInFront("t", "/git/a")
    expect([shownOverviews.get().t, shownKinds(), collapse.mock.calls.length]).toEqual([undefined, [sessionWorkView.kind], 0])
    pressSessionInFront("t", "/git/a")
    expect(collapse).toHaveBeenCalledOnce()
  })

  it("leaves the factory of all plans when pressed or picked in its inbox", () => {
    toggleMode(factoryView, { repo: "/git/a" })
    pressSessionInFront("t", "/git/a")
    expect(shownKinds()).not.toContain(factoryView.kind)
    toggleMode(factoryView, { repo: "/git/a" })
    followPickedSession("t", false)
    expect(shownKinds()).not.toContain(factoryView.kind)
  })

  it("opens no factory of its own, only that of a project", () => {
    toggleMode(factoryView)
    expect(shownKinds()).toEqual([])
    toggleMode(factoryView, { repo: "/git/a" })
    expect(shownKinds()).toContain(factoryView.kind)
  })

  it("closes the factory of the session before it, once it is in front", () => {
    frontThread.set({ tabId: "tab-a", threadId: "before", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
    toggleMode(factoryView)
    frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: false } as NonNullable<ReturnType<typeof frontThread.get>>)
    expect(shownKinds()).not.toContain(factoryView.kind)
  })

  it("leaves the factory of the tab before it open there", () => {
    frontThread.set({ tabId: "tab-a", threadId: "before", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
    toggleMode(factoryView)
    // A tab's thread is published before the tab is known to be in front
    frontThread.set({ tabId: "tab-b", threadId: "t", repo: "/git/a", isFactorySession: false } as NonNullable<ReturnType<typeof frontThread.get>>)
    frontTab.set("tab-b")
    expect(shownKinds()).not.toContain(factoryView.kind)
    frontThread.set({ tabId: "tab-a", threadId: "before", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
    frontTab.set("tab-a")
    expect(shownKinds()).toContain(factoryView.kind)
  })
})

it("opens the factory of a picked supervisor before its work was read", () => {
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: false } as NonNullable<ReturnType<typeof frontThread.get>>)
  followPickedSession("t", true)
  expect(openViews.get().some(({ kind }) => kind === factoryView.kind)).toBe(true)
})

it("shows no side panel beside the overview of a picked session, and its work once pressed", () => {
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  const shownKinds = () => openViews.get().map(({ kind }) => kind)
  showOverview("t")
  followPickedSession("t", true)
  expect(shownKinds()).toEqual([factoryView.kind])
  pressSessionInFront("t", "/git/a")
  expect(shownKinds()).toContain(sessionWorkView.kind)
})

describe("a session whose factory work is not known yet", () => {
  const publish = (threadId: string, isFactorySession: boolean | null) =>
    frontThread.set({ tabId: "tab-a", threadId, repo: "/git/a", isFactorySession } as NonNullable<ReturnType<typeof frontThread.get>>)
  const isFactoryOpen = () => openViews.get().some(({ kind }) => kind === factoryView.kind)

  beforeEach(() => {
    frontTab.set("tab-a")
    publish("t", null)
    toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
  })

  it.each([
    ["picked", () => followPickedSession("t", false)],
    ["pressed", () => pressSessionInFront("t", "/git/a")],
  ])("keeps the factory once %s, and leaves it only when the session has no factory work", (_case, open) => {
    open()
    expect(isFactoryOpen()).toBe(true)
    publish("t", true)
    expect(isFactoryOpen()).toBe(true)

    publish("t", null)
    open()
    if (!isFactoryOpen()) open()
    publish("t", false)
    expect(isFactoryOpen()).toBe(false)
  })

  it.each([
    ["pressed", () => pressSessionInFront("t", "/git/a")],
    ["entered from its overview", () => enterFromOverview("t")],
  ])("keeps the work beside the chat once %s, also when the factory closes", (_case, enter) => {
    showOverview("t")
    followPickedSession("t", false)
    enter()
    publish("t", false)
    expect(openViews.get().map(({ kind, dockedIn }) => [kind, dockedIn])).toEqual([[sessionWorkView.kind, "tab-a"]])
  })

  it("forgets that a session was entered once another one was in front", () => {
    pressSessionInFront("t", "/git/a")
    publish("other", true)
    for (const { id, kind } of openViews.get()) if (kind === sessionWorkView.kind) closeView(id)
    publish("t", null)
    publish("t", false)
    expect(openViews.get()).toEqual([])
  })

  it("keeps the factory of a project the user opened after leaving the one of the pick", () => {
    followPickedSession("t", false)
    leaveMode()
    toggleMode(factoryView, { repo: "/git/b" })
    publish("t", false)
    expect(isFactoryOpen()).toBe(true)
  })
})

it("shows the work of each tab's session in its own side panel, without a second one", () => {
  const workTabs = () => openViews.get().filter(({ kind }) => kind === sessionWorkView.kind).map(({ dockedIn }) => dockedIn).sort()
  for (const tab of ["a", "b", "a", "b"]) {
    frontTab.set(tab)
    showSessionWork()
  }
  expect(workTabs()).toEqual(["a", "b"])
})
