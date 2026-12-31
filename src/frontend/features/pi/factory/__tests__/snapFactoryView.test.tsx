// The page of a factory entry follows its view's path without losing what is typed in it; the overview is slim only in the sidebar.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"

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

import { frontTab, showContent, showStage } from "@/components/ui/snap-view/content"
import { SnapContentLayer, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { closeView, floatView, openViews } from "@/components/ui/snap-view/openViews"
import { modeRepo, toggleMode } from "@/components/ui/snap-view/sidebarTools"
import { frontThread } from "../../frontThread"
import { shownOverviews, showOverview } from "../../session-page/shownOverviews"
import { itemPath, parseItemPath } from "../factoryPaths"
import { factoryItemView, factoryView, pressSessionInFront } from "../snapFactoryView"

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
  frontThread.set({ threadId: "t", repo: "/git/a" } as NonNullable<ReturnType<typeof frontThread.get>>)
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
  frontThread.set({ threadId: "t", repo: "/git/a-worktrees/x" } as NonNullable<ReturnType<typeof frontThread.get>>)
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
  frontThread.set({ threadId: "t", repo: "/git/a" } as NonNullable<ReturnType<typeof frontThread.get>>)
  const isFactoryOpen = () => openViews.get().some(({ kind }) => kind === factoryView.kind)
  showOverview("t")
  pressSessionInFront("t", "/git/a")
  expect([shownOverviews.get().t, isFactoryOpen()]).toEqual([undefined, true])
  pressSessionInFront("t", "/git/a")
  expect(isFactoryOpen()).toBe(false)
})

it("a press on an overview below a graph closes the graph and shows the chat with its factory", () => {
  frontTab.set("tab-a")
  frontThread.set({ threadId: "t", repo: "/git/a" } as NonNullable<ReturnType<typeof frontThread.get>>)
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
  frontThread.set({ threadId: "t", repo: "/git/a" } as NonNullable<ReturnType<typeof frontThread.get>>)
  pressSessionInFront("t", "/git/a")
  showOverview("t")
  pressSessionInFront("t", "/git/a")
  expect(shownOverviews.get().t).toBeUndefined()
  expect(openViews.get().some(({ kind }) => kind === factoryView.kind)).toBe(true)
})
