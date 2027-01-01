import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { Blocks } from "lucide-react"
import { useLayoutEffect } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { centerNeeds, leftCover, rightPanel, uncoverCenter } from "@/components/ui/center"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { dockView, openView, openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { enterMode } from "@/components/ui/snap-view/sidebarTools"
import { sidebarTakeover } from "@/components/ui/SidebarTakeover"
import { DEVICE_SETTINGS, readDeviceSetting, writeDeviceSetting } from "@/lib/settings/deviceSettings"
import { SidebarProvider, useSidebar } from "../SidebarContext"
import { SidebarToggleButton } from "../SidebarToggleButton"

const TOOL = defineSnapView({
  kind: "tool", noun: "tool", icon: Blocks, useTitle: () => "tool", showsFile: false,
  sidebarTool: { order: 1, scope: "settings" },
})

const DOCUMENT = defineSnapView({ kind: "text", noun: "text", icon: Blocks, useTitle: () => "text" })
const dock = (kind: string) => act(() => dockView(openView(kind, { path: "", projectSlug: null }), SIDEBAR_DOCK))

const sidebar = {} as ReturnType<typeof useSidebar>
function Probe() {
  const current = useSidebar()
  useLayoutEffect(() => { Object.assign(sidebar, current) })
  return null
}

/** Puts the files of a diff in front over the navigation. */
function layFilesOver() {
  const show = (shown: { isOpen?: boolean; isCovering?: boolean }) => {
    const claim = sidebarTakeover.get()
    if (claim) sidebarTakeover.set({ ...claim, ...shown })
  }
  act(() => sidebarTakeover.set({ host: document.createElement("div"), isOpen: true, isCovering: true, show }))
}

function open(windowWidth: number) {
  vi.stubGlobal("innerWidth", windowWidth)
  render(<SidebarProvider><Probe /></SidebarProvider>)
}

beforeEach(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, false))
afterEach(() => {
  cleanup()
  act(() => { sidebarTakeover.set(null); openViews.set([]) })
  localStorage.clear()
  vi.unstubAllGlobals()
})

it("gives the navigation its default width back once what lay over it is gone", () => {
  open(1440)
  act(() => sidebar.setWidth(450))
  dock(TOOL.kind)
  act(() => sidebar.setWidth(333))
  act(() => openViews.set([]))
  expect(sidebar.width).toBe(280)
  dock(TOOL.kind)
  expect(sidebar.width).toBe(333)
})

it("lets content dragged too wide take the center, and gives it back at the last width that fit", () => {
  open(1440)
  dock(DOCUMENT.kind)
  act(() => sidebar.setWidth(700))
  act(() => sidebar.setWidth(1200))
  expect(sidebar.isCoveringCenter).toBe(true)
  act(() => { uncoverCenter() })
  expect(sidebar).toMatchObject({ isCoveringCenter: false, collapsed: false, width: 700 })
})

it("shows content or the center, never both, in a window too narrow for them", () => {
  open(700)
  dock(DOCUMENT.kind)
  expect(sidebar.isCoveringCenter).toBe(true)
  act(() => { uncoverCenter() })
  expect(sidebar).toMatchObject({ isCoveringCenter: false, collapsed: true })
})

it("closes content pulled off a center it has no room beside, and keeps its width for a wider window", () => {
  open(560)
  dock(DOCUMENT.kind)
  const shareBefore = readDeviceSetting(DEVICE_SETTINGS.sidebarContentShare)
  act(() => sidebar.setWidth(sidebar.maxWidth!))
  expect(sidebar).toMatchObject({ isCoveringCenter: false, collapsed: true })
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarContentShare)).toBe(shareBefore)
})

it("stays as wide as it was while a diff's changed files lie over the navigation, and afterwards", () => {
  open(1440)
  act(() => sidebar.setWidth(350))
  layFilesOver()
  expect(sidebar.width).toBe(350)
  act(() => sidebarTakeover.set(null))
  expect(sidebar.width).toBe(350)
})

it("keeps the width of a sidebar tool while a diff's changed files lie over it", () => {
  open(1440)
  dock(TOOL.kind)
  act(() => sidebar.setWidth(410))
  layFilesOver()
  expect(sidebar.width).toBe(410)
})

it("joins a panel dragged over the center, but not a diff, which stays a card of its own", () => {
  open(1440)
  const coverWith = (isCentered: boolean) => act(() => rightPanel.set({
    isCovering: true, isCentered, isBarless: isCentered, collapse: vi.fn(), setCovering: vi.fn(),
  }))
  coverWith(false)
  expect(sidebar.isJoined).toBe(true)
  coverWith(true)
  expect(sidebar.isJoined).toBe(false)
  act(() => rightPanel.set(null))
})

it("never lets a list take the center", () => {
  open(700)
  layFilesOver()
  expect(sidebar.isCoveringCenter).toBe(false)
  expect(leftCover.get()).toBeNull()
})

it("narrows content when the chat beside it needs more room", () => {
  open(1000)
  dock(DOCUMENT.kind)
  act(() => sidebar.setWidth(500))
  const needsBefore = centerNeeds.get()
  act(() => centerNeeds.set(600))
  expect(sidebar).toMatchObject({ isCoveringCenter: false, width: 380 })
  act(() => centerNeeds.set(needsBefore))
  expect(sidebar.width).toBe(500)
})

it("leaves an open tool with the top bar's button, and closes the sidebar with the next press", () => {
  render(<SidebarProvider><Probe /><SidebarToggleButton /></SidebarProvider>)
  act(() => enterMode(TOOL))
  fireEvent.click(screen.getByRole("button", { name: "Close tool" }))
  expect(openViews.get()).toEqual([])
  expect(sidebar.collapsed).toBe(false)
  fireEvent.click(screen.getByRole("button", { name: "Close sidebar" }))
  expect(sidebar.collapsed).toBe(true)
  fireEvent.click(screen.getByRole("button", { name: "Open sidebar" }))
  expect(sidebar.collapsed).toBe(false)
})
