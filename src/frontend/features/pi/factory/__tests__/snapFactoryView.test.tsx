// The page of a factory entry follows its view's path without losing what is typed in it.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

vi.mock("../ThreadItemPage", () => ({
  ThreadItemPage: ({ item }: { item: { itemId: string } }) => <>
    <p>page of {item.itemId}</p>
    <input aria-label="Answer" />
  </>,
}))
vi.mock("@/features/threads/sessionCheckouts", async (importOriginal) => ({
  ...await importOriginal<object>(),
  usePiRepositories: () => [{ name: "a", path: "/git/a", worktrees_path: "/worktrees/a" }],
}))
vi.mock("@/features/factory/panel/FactorySidebar", () => ({ FactorySidebar: () => <p>the plans</p> }))

import { frontTab, showContent, showStage } from "@/components/ui/snap-view/content"
import { SnapContentLayer, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { closeView, dockView, openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { leaveMode, modeRepo, toggleMode } from "@/components/ui/snap-view/sidebarTools"
import { frontThread } from "../../frontThread"
import { itemPath, parseItemPath } from "../factoryPaths"
import { factoryItemView, factoryView, followPickedSession, pressSessionInFront } from "../snapFactoryView"

afterEach(() => {
  cleanup()
  for (const { id } of openViews.get()) closeView(id)
  frontTab.set(null)
  frontThread.set(null)
})

const ITEM = { brainstormRef: { repo: "/git/a", store: "/git/a" }, threadId: "t" }

it.each([
  ["a plan", ["plan", "overview"], "plan"],
  ["a goal of a plan", ["plan", "spec-a"], "spec-a"],
  ["a plan shown as its graph", ["plan", "overview", "work"], "plan"],
])("still opens a stored path of %s from before goals had their own page", (_case, parts, itemId) => {
  expect(parseItemPath(JSON.stringify(["/git/a", "/git/a", "t", ...parts]))).toEqual({ ...ITEM, itemId })
})

it("keeps a half-typed answer when the same page is opened again, and starts another page without it", async () => {
  frontTab.set("tab-a")
  const open = (itemId: string) => showContent(factoryItemView, { path: itemPath({ ...ITEM, itemId }) })
  const id = open("plan")
  render(<><SnapSlot id={id} /><SnapContentLayer /></>)
  const answer = await screen.findByLabelText("Answer") as HTMLInputElement
  fireEvent.change(answer, { target: { value: "half" } })
  act(() => void open("plan"))
  expect(screen.getByLabelText("Answer")).toBe(answer)
  expect(answer.value).toBe("half")
  act(() => void open("other"))
  expect(screen.getByText("page of other")).toBeTruthy()
  expect((screen.getByLabelText("Answer") as HTMLInputElement).value).toBe("")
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

  it("comes to the sidebar in front for another project's button when it lies in a side panel", () => {
    const [{ id }] = openViews.get().filter(({ kind }) => kind === factoryView.kind)
    dockView(id, "moved-a")
    showSessionWithoutFactory("moved-b")
    toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
    expect(factories()).toEqual([[SIDEBAR_DOCK, "/git/b"]])
  })
})

it("steps out as Escape does when the session in front is pressed again: first its plan, then the factory", () => {
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  const shownKinds = () => openViews.get().map(({ kind }) => kind).sort()
  pressSessionInFront("/git/a")
  const factoryAndPage = shownKinds()
  expect(factoryAndPage).toHaveLength(2)
  showContent(factoryItemView, { path: itemPath({ ...ITEM, itemId: "plan" }) })
  pressSessionInFront("/git/a")
  expect(shownKinds()).toEqual(factoryAndPage)
  pressSessionInFront("/git/a")
  expect(shownKinds()).toEqual([])
})

it("shows the session's factory when that of another project is open, and steps out of its own opened by project", () => {
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a-worktrees/x", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  const isFactoryOpen = () => openViews.get().some(({ kind }) => kind === factoryView.kind)
  toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
  pressSessionInFront("/git/a")
  expect([isFactoryOpen(), modeRepo(factoryView.kind)]).toEqual([true, null])
  pressSessionInFront("/git/a")
  expect(isFactoryOpen()).toBe(false)

  toggleMode(factoryView, { repo: "/git/a", isOfRepo: true })
  pressSessionInFront("/git/a")
  expect(isFactoryOpen()).toBe(false)
})

describe("a session without factory work", () => {
  const shownKinds = () => openViews.get().map(({ kind }) => kind)

  beforeEach(() => {
    frontTab.set("tab-a")
    frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: false } as NonNullable<ReturnType<typeof frontThread.get>>)
  })

  it("shows its chat alone when pressed below a graph", () => {
    showStage(factoryItemView, { path: "", title: "All plans" })
    pressSessionInFront("/git/a")
    expect(shownKinds()).toEqual([])
  })

  it("leaves the factory of all plans when pressed or picked in its inbox", () => {
    toggleMode(factoryView, { repo: "/git/a" })
    pressSessionInFront("/git/a")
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
    ["pressed", () => pressSessionInFront("/git/a")],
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

  it("keeps the factory of a project the user opened after leaving the one of the pick", () => {
    followPickedSession("t", false)
    leaveMode()
    toggleMode(factoryView, { repo: "/git/b" })
    publish("t", false)
    expect(isFactoryOpen()).toBe(true)
  })
})
