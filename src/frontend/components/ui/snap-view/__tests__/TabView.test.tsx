import { act, render, screen } from "@testing-library/react"
import { StickyNote } from "lucide-react"
import { beforeEach, expect, it, vi } from "vitest"
import { TabContext, type TabContextValue, type WorkspaceItem } from "@/contexts/TabContext"
import { defineSnapView, viewTabItem } from "../defineSnapView"
import { closeView, navigateView } from "../openViews"
import { TabView } from "../TabView"

const testView = defineSnapView({
  kind: "tab-view-test", noun: "test", icon: StickyNote, useTitle: ({ path }) => `Name of ${path}`,
  render: ({ id, path }) => <><p>{path}</p><button onClick={() => navigateView(id, { path: "second" })}>Next</button><button onClick={() => closeView(id)}>Close</button></>,
})
const setWorkspaceItem = vi.fn()
const dropItem = vi.fn()

function show(item: WorkspaceItem) {
  const value = { tab: { id: "one", workspaceItem: item }, isActive: true, setWorkspaceItem, dropItem } as unknown as TabContextValue
  render(<TabContext.Provider value={value}><TabView item={item} /></TabContext.Provider>)
}

beforeEach(() => vi.clearAllMocks())

it("fills a tab with any view, names the tab and lets the content move on or close", () => {
  const item = viewTabItem(testView, { path: "first", projectSlug: null })!
  show(item)
  expect(screen.getByText("first")).toBeInTheDocument()
  expect(setWorkspaceItem).toHaveBeenLastCalledWith({ ...item, viewName: "Name of first" })
  act(() => screen.getByText("Next").click())
  expect(setWorkspaceItem).toHaveBeenLastCalledWith(expect.objectContaining({ kind: "view", view: "tab-view-test", path: "second" }))
  act(() => screen.getByText("Close").click())
  expect(dropItem).toHaveBeenCalledTimes(1)
})

it("says so when a saved tab names a view that is gone", () => {
  show({ kind: "view", view: "gone", path: "x", projectSlug: null })
  expect(screen.getByText("This view no longer exists")).toBeInTheDocument()
})
