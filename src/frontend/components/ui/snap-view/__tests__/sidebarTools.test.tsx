// The sidebar's tool buttons and shortcuts: how a tool opens, floats, gives way and closes, and what the sidebar does.
import { act, fireEvent, render, renderHook, screen } from "@testing-library/react"
import { Blocks } from "lucide-react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { defineSnapView, openSnapView, type SnapViewKind } from "../defineSnapView"
import { closeView, dockView, floatView, navigateView, openViews, PUT_AWAY, SIDEBAR_DOCK, tabViewId } from "../openViews"
import { SidebarHead } from "../SidebarView"
import { frontTab, showContent, showStage } from "../content"
import { closePagesOverCompanion, dockInSidebar, enterMode, leaveMode, toggleMode, useIsToolShown, useModeRepo } from "../sidebarTools"
import { DEVICE_SETTINGS, readDeviceSetting, writeDeviceSetting } from "@/lib/settings/deviceSettings"

const view = (kind: string, order?: number) => defineSnapView({
  kind, noun: kind, icon: Blocks, useTitle: () => kind, showsFile: false,
  ...(order !== undefined && { sidebarTool: { order, scope: "app" as const, windowSize: { width: 700, height: 500 } } }),
})
const second = view("second", 2)
const first = view("first", 1)
const drawing = view("drawing")
const page = view("page")

const tool = (name: string) => screen.getByRole("button", { name })
const press = (name: string) => fireEvent.click(tool(name))
const isPressed = (name: string) => tool(name).getAttribute("aria-pressed") === "true"
const shown = () => openViews.get().map(({ kind, dockedIn }) => [kind, dockedIn])

beforeEach(() => {
  act(() => { openViews.set([]); writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, false) })
  render(<SidebarHead hasTools onCollapse={vi.fn()} />)
})

it("opens a tool in the sidebar at once, lights its button up, and closes it with the same button", () => {
  expect(screen.getAllByRole("button").map((button) => button.getAttribute("aria-label"))).toEqual(["first", "second", "Close sidebar"])
  press("first")
  expect(shown()).toEqual([["first", SIDEBAR_DOCK]])
  expect(isPressed("first")).toBe(true)
  press("first")
  expect(shown()).toEqual([])
  expect(isPressed("first")).toBe(false)
})

it("puts a tool in the place of the one before, which opens again where it was left", () => {
  press("first")
  act(() => navigateView(openViews.get()[0].id, { path: "a topic" }))
  press("second")
  expect(shown()).toEqual([["second", SIDEBAR_DOCK]])
  press("first")
  expect(openViews.get()).toMatchObject([{ kind: "first", path: "a topic" }])
})

it("takes the tool out as a window of its own size; its button stays lit and closes the window", () => {
  press("second")
  press("Float second")
  expect(openViews.get()).toMatchObject([{ kind: "second", dockedIn: null, rect: { width: 700, height: 500 } }])
  expect(isPressed("second")).toBe(true)
  expect(screen.queryByRole("button", { name: "Float second" })).toBeNull()
  press("second")
  expect(shown()).toEqual([])
})

it("covers another view while a tool is open, and closes a tool when a view takes its place", () => {
  const params = { path: "a.canvas", projectSlug: null }
  act(() => dockView(openSnapView(drawing, params), SIDEBAR_DOCK))
  press("first")
  expect(shown()).toEqual([["drawing", PUT_AWAY], ["first", SIDEBAR_DOCK]])
  press("second")
  expect(shown()).toEqual([["drawing", PUT_AWAY], ["second", SIDEBAR_DOCK]])
  act(() => { leaveMode() })
  expect(shown()).toEqual([["drawing", SIDEBAR_DOCK]])
  press("first")
  act(() => dockInSidebar(openSnapView(drawing, params)))
  expect(shown()).toEqual([["drawing", SIDEBAR_DOCK]])
})

it("opens a shut sidebar for a tool's shortcut and shuts it again when the tool closes, by key or button", () => {
  const isCollapsed = () => readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)
  act(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, true))
  for (const close of [() => act(() => toggleMode(first)), () => press("first")]) {
    act(() => toggleMode(first))
    expect(shown()).toEqual([["first", SIDEBAR_DOCK]])
    expect(isCollapsed()).toBe(false)
    close()
    expect(shown()).toEqual([])
    expect(isCollapsed()).toBe(true)
  }
})

it("shows a tool hidden in a shut sidebar on its shortcut, and leaves an open sidebar open", () => {
  press("first")
  act(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, true))
  act(() => toggleMode(first))
  expect(shown()).toEqual([["first", SIDEBAR_DOCK]])
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)).toBe(false)
  press("second")
  press("second")
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)).toBe(false)
})

it("leaves the sidebar open when the tool a shortcut opened it for was taken out and another one closes", () => {
  act(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, true))
  act(() => toggleMode(first))
  press("Float first")
  press("second")
  press("second")
  expect(shown()).toEqual([["first", null]])
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)).toBe(false)
})

it("keeps the docked tool's mode when another tool's window closes", () => {
  press("first")
  press("Float first")
  act(() => toggleMode(second, { repo: "/project" }))
  const repo = renderHook(() => useModeRepo("second"))
  act(() => toggleMode(first))
  expect(shown()).toEqual([["second", SIDEBAR_DOCK]])
  expect(repo.result.current).toBe("/project")
})

it("tells an overview in the sidebar from one of the same kind that fills a tab", () => {
  act(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, false))
  press("first")
  const [{ id }] = openViews.get()
  const inSidebar = renderHook(() => useIsToolShown(id))
  const inTab = renderHook(() => useIsToolShown(tabViewId("t1")))
  act(() => frontTab.set("t1"))
  expect([inSidebar.result.current, inTab.result.current]).toEqual([true, true])
  act(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, true))
  expect([inSidebar.result.current, inTab.result.current]).toEqual([false, true])
  act(() => { writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, false); frontTab.set("t2") })
  // The other tab is in no mode
  expect([inSidebar.result.current, inTab.result.current]).toEqual([false, false])
  act(() => frontTab.set(null))
})

it("leaves a mode with all that was opened from it, and nothing else, and shuts the sidebar it opened", () => {
  act(() => { writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, true); frontTab.set("t3") })
  act(() => void showContent(drawing, { path: "before" }))
  act(() => toggleMode(first))
  act(() => { showContent(page, { path: "page" }); showStage(page, { path: "graph" }) })
  expect(shown()).toHaveLength(4)
  act(() => void leaveMode())
  expect(shown()).toEqual([["drawing", "t3"]])
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)).toBe(true)
  act(() => frontTab.set(null))
})

it("keeps a mode with its tab: another tab has its own sidebar, and coming back brings the mode back where it was", () => {
  act(() => { writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, true); frontTab.set("t4") })
  act(() => toggleMode(first))
  act(() => navigateView(openViews.get()[0].id, { path: "a topic" }))
  act(() => void showContent(page, { path: "page" }))
  act(() => frontTab.set("t5"))
  expect(shown()).toEqual([["page", "t4"]])
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)).toBe(true)
  act(() => frontTab.set("t4"))
  expect(openViews.get()).toMatchObject([{ kind: "page" }, { kind: "first", path: "a topic", dockedIn: SIDEBAR_DOCK }])
  act(() => void leaveMode())
  expect(shown()).toEqual([])
  act(() => frontTab.set(null))
})

it("closes what covers the chat when another mode is entered", () => {
  act(() => { frontTab.set("tab"); showStage(page, { path: "session" }) })
  press("first")
  expect(shown()).toEqual([["first", SIDEBAR_DOCK]])
  act(() => frontTab.set(null))
})

describe("a mode's companion", () => {
  let accompanied: SnapViewKind
  // Defined late: a tool adds its button to every sidebar head
  beforeAll(() => {
    const companion = view("companion")
    accompanied = defineSnapView({
      ...view("accompanied"),
      sidebarTool: { order: 3, scope: "app", windowSize: { width: 700, height: 500 }, companion: () => companion },
    })
  })
  const companions = () => openViews.get().filter(({ kind }) => kind === "companion").map(({ dockedIn }) => dockedIn).sort()
  afterEach(() => act(() => { openViews.set([]); frontTab.set(null) }))

  it("belongs to its tab: the mode entered in another tab leaves it there", () => {
    act(() => { frontTab.set("t6"); enterMode(accompanied) })
    act(() => { frontTab.set("t7"); enterMode(accompanied) })
    expect(companions()).toEqual(["t6", "t7"])
  })

  it("comes back on request while the mode is open, so that the pages over it can close", () => {
    act(() => { frontTab.set("t8"); enterMode(accompanied) })
    act(() => { closeView(openViews.get().find(({ kind }) => kind === "companion")!.id); showContent(page, { path: "plan" }) })
    act(() => { enterMode(accompanied, { withCompanion: true }); closePagesOverCompanion() })
    expect(shown().map(([kind]) => kind).sort()).toEqual(["accompanied", "companion"])
  })

  it("stays the window the user made of it, without a second one", () => {
    act(() => { frontTab.set("t9"); enterMode(accompanied) })
    act(() => void floatView(openViews.get().find(({ kind }) => kind === "companion")!.id))
    act(() => enterMode(accompanied, { withCompanion: true }))
    expect(companions()).toEqual([null])
  })
})
