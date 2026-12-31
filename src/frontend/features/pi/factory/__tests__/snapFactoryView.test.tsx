// The page of a factory entry follows its view's path without losing what is typed in it; the overview is slim only in the sidebar.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

vi.mock("../ThreadItemPage", () => ({
  ThreadItemPage: ({ item, onSelectTab }: { item: { itemId: string; tab: string }; onSelectTab: (tab: string) => void }) => <>
    <p>{item.itemId} {item.tab}</p>
    <input aria-label="Answer" />
    <button type="button" onClick={() => onSelectTab("spec-b")}>B</button>
  </>,
}))
vi.mock("@/features/factory/panel/FactorySidebar", async () => {
  const { useContext } = await import("react")
  const { SlimTreeContext } = await import("@/features/factory/panel/PlanTree")
  return { FactorySidebar: () => <p>{useContext(SlimTreeContext) ? "slim trees" : "trees with figures"}</p> }
})

import { rightPanel } from "@/components/ui/center"
import { frontTab, showContent, showStage } from "@/components/ui/snap-view/content"
import { SnapContentLayer, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { closeView, floatView, openViews } from "@/components/ui/snap-view/openViews"
import { leaveMode, modeRepo, toggleMode } from "@/components/ui/snap-view/sidebarTools"
import { frontThread } from "../../frontThread"
import { shownOverviews, showOverview } from "../../session-page/shownOverviews"
import { itemPath, parseItemPath } from "../factoryPaths"
import { DEVICE_SETTINGS, readDeviceSetting, writeDeviceSetting } from "@/lib/settings/deviceSettings"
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
  frontThread.set({ threadId: null, repo: "/git/a" } as NonNullable<ReturnType<typeof frontThread.get>>)
  toggleMode(factoryView)
  const [{ id }] = openViews.get()
  render(<><SnapSlot id={id} /><SnapContentLayer /></>)
  expect(await screen.findByText("slim trees")).toBeTruthy()
  act(() => floatView(id))
  expect(screen.getByText("trees with figures")).toBeTruthy()
})

it("steps out as Escape does when the session in front is pressed again: first its plan, then the factory", () => {
  frontTab.set("tab-a")
  frontThread.set({ threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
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
  frontThread.set({ threadId: "t", repo: "/git/a-worktrees/x", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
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
  frontThread.set({ threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  const isFactoryOpen = () => openViews.get().some(({ kind }) => kind === factoryView.kind)
  showOverview("t")
  pressSessionInFront("t", "/git/a")
  expect([shownOverviews.get().t, isFactoryOpen()]).toEqual([undefined, true])
  pressSessionInFront("t", "/git/a")
  expect(isFactoryOpen()).toBe(false)
})

it("a press on an overview below a graph closes the graph and shows the chat with its factory", () => {
  frontTab.set("tab-a")
  frontThread.set({ threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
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
  frontThread.set({ threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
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
    frontThread.set({ threadId: "t", repo: "/git/a", isFactorySession: false } as NonNullable<ReturnType<typeof frontThread.get>>)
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
    toggleMode(factoryView)
    pressSessionInFront("t", "/git/a")
    expect(shownKinds()).not.toContain(factoryView.kind)
    toggleMode(factoryView)
    followPickedSession("t", false)
    expect(shownKinds()).not.toContain(factoryView.kind)
  })
})

it("opens the factory of a picked supervisor on its own plans, also after all plans were shown", () => {
  frontTab.set("tab-a")
  frontThread.set({ threadId: "t", repo: "/git/a", isFactorySession: false } as NonNullable<ReturnType<typeof frontThread.get>>)
  writeDeviceSetting(DEVICE_SETTINGS.factoryPlanScope, "global")
  followPickedSession("t", true)
  expect(openViews.get().some(({ kind }) => kind === factoryView.kind)).toBe(true)
  expect(readDeviceSetting(DEVICE_SETTINGS.factoryPlanScope)).toBe("local")
})

it("shows no side panel beside the overview of a picked session, and its work once pressed", () => {
  frontTab.set("tab-a")
  frontThread.set({ threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  const shownKinds = () => openViews.get().map(({ kind }) => kind)
  showOverview("t")
  followPickedSession("t", true)
  expect(shownKinds()).toEqual([factoryView.kind])
  pressSessionInFront("t", "/git/a")
  expect(shownKinds()).toContain(sessionWorkView.kind)
})

describe("a session whose factory work is not known yet", () => {
  const publish = (threadId: string, isFactorySession: boolean | null) =>
    frontThread.set({ threadId, repo: "/git/a", isFactorySession } as NonNullable<ReturnType<typeof frontThread.get>>)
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

  it("keeps the factory when another session came to the front meanwhile", () => {
    followPickedSession("t", false)
    publish("other", false)
    publish("t", false)
    expect(isFactoryOpen()).toBe(true)
  })

  it("keeps a factory the user opened after leaving the one of the pick", () => {
    followPickedSession("t", false)
    leaveMode()
    toggleMode(factoryView)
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
