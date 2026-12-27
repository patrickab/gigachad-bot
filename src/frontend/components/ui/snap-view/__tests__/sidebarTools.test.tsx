/** The sidebar's head opens a tool in the sidebar, shows that it is open, and closes it again; one tool takes another's place. */
import { act, fireEvent, render, renderHook, screen } from "@testing-library/react"
import { Blocks } from "lucide-react"
import { beforeEach, expect, it, vi } from "vitest"
import { defineSnapView, openSnapView } from "../defineSnapView"
import { dockView, navigateView, openViews, SIDEBAR_DOCK, tabViewId } from "../openViews"
import { SidebarHead } from "../SidebarView"
import { frontTab } from "../content"
import { dockInSidebar, toggleToolByKey, useIsToolShown } from "../sidebarTools"
import { DEVICE_SETTINGS, readDeviceSetting, writeDeviceSetting } from "@/lib/settings/deviceSettings"

const view = (kind: string, order?: number) => defineSnapView({
  kind, noun: kind, icon: Blocks, useTitle: () => kind, showsFile: false,
  ...(order !== undefined && { sidebarTool: { order, windowSize: { width: 700, height: 500 } } }),
})
view("second", 2)
const first = view("first", 1)
const drawing = view("drawing")

const tool = (name: string) => screen.getByRole("button", { name })
const press = (name: string) => fireEvent.click(tool(name))
const isPressed = (name: string) => tool(name).getAttribute("aria-pressed") === "true"
const shown = () => openViews.get().map(({ kind, dockedIn }) => [kind, dockedIn])

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => void stored.set(key, value), removeItem: (key: string) => void stored.delete(key),
  })
  act(() => openViews.set([]))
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

it("lets another view float again when a tool takes its place, and a tool close when a view takes its place", () => {
  const params = { path: "a.canvas", projectSlug: null }
  act(() => dockView(openSnapView(drawing, params), SIDEBAR_DOCK))
  press("first")
  expect(shown()).toEqual([["drawing", null], ["first", SIDEBAR_DOCK]])
  act(() => dockInSidebar(openSnapView(drawing, params)))
  expect(shown()).toEqual([["drawing", SIDEBAR_DOCK]])
})

it("opens a shut sidebar for a tool's shortcut and shuts it again when the tool closes, by key or button", () => {
  const isCollapsed = () => readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)
  act(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, true))
  for (const close of [() => act(() => toggleToolByKey(first)), () => press("first")]) {
    act(() => toggleToolByKey(first))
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
  act(() => toggleToolByKey(first))
  expect(shown()).toEqual([["first", SIDEBAR_DOCK]])
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)).toBe(false)
  press("second")
  press("second")
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)).toBe(false)
})

it("leaves the sidebar open when the tool a shortcut opened it for was taken out and another one closes", () => {
  act(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, true))
  act(() => toggleToolByKey(first))
  press("Float first")
  press("second")
  press("second")
  expect(shown()).toEqual([["first", null]])
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed)).toBe(false)
})

it("tells an overview in the sidebar from one of the same kind that fills a tab", () => {
  act(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, false))
  press("first")
  const inSidebar = renderHook(() => useIsToolShown(openViews.get()[0].id))
  const inTab = renderHook(() => useIsToolShown(tabViewId("t1")))
  act(() => frontTab.set("t1"))
  expect([inSidebar.result.current, inTab.result.current]).toEqual([true, true])
  act(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, true))
  expect([inSidebar.result.current, inTab.result.current]).toEqual([false, true])
  act(() => { writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, false); frontTab.set("t2") })
  expect([inSidebar.result.current, inTab.result.current]).toEqual([true, false])
  act(() => frontTab.set(null))
})
