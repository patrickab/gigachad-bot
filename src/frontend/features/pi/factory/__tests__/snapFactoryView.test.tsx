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

import { frontTab, showContent } from "@/components/ui/snap-view/content"
import { SnapContentLayer, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { closeView, floatView, openViews } from "@/components/ui/snap-view/openViews"
import { toggleSidebarTool } from "@/components/ui/snap-view/sidebarTools"
import { frontThread } from "../../frontThread"
import { itemPath, parseItemPath } from "../factoryPaths"
import { factoryItemView, factoryView } from "../snapFactoryView"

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
  toggleSidebarTool(factoryView)
  const [{ id }] = openViews.get()
  render(<><SnapSlot id={id} /><SnapContentLayer /></>)
  expect(await screen.findByText("slim trees")).toBeTruthy()
  act(() => floatView(id))
  expect(screen.getByText("trees with figures")).toBeTruthy()
})
