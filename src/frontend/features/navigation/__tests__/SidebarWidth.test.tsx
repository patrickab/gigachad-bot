import { act, cleanup, render } from "@testing-library/react"
import { useLayoutEffect } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { centerNeeds, leftCover, uncoverCenter } from "@/components/ui/center"
import { sidebarTakeover } from "@/components/ui/SidebarTakeover"
import { DEVICE_SETTINGS, readDeviceSetting, writeDeviceSetting } from "@/lib/settings/deviceSettings"
import { SidebarProvider, useSidebar } from "../SidebarContext"

const sidebar = {} as ReturnType<typeof useSidebar>
function Probe() {
  const current = useSidebar()
  useLayoutEffect(() => { Object.assign(sidebar, current) })
  return null
}

/** Puts `holds` over the navigation as a view of the tab in front does. */
function layOver(holds: "list" | "content") {
  const show = (shown: { isOpen?: boolean; isCovering?: boolean }) => {
    const claim = sidebarTakeover.get()
    if (claim) sidebarTakeover.set({ ...claim, ...shown })
  }
  act(() => sidebarTakeover.set({ host: document.createElement("div"), holds, reservedWidth: 0, isOpen: true, isCovering: true, show }))
}

function open(windowWidth: number) {
  vi.stubGlobal("innerWidth", windowWidth)
  render(<SidebarProvider><Probe /></SidebarProvider>)
}

beforeEach(() => writeDeviceSetting(DEVICE_SETTINGS.sidebarCollapsed, false))
afterEach(() => {
  cleanup()
  act(() => sidebarTakeover.set(null))
  localStorage.clear()
  vi.unstubAllGlobals()
})

it("gives the navigation its default width back once what lay over it is gone", () => {
  open(1440)
  act(() => sidebar.setWidth(450))
  layOver("list")
  act(() => sidebar.setWidth(333))
  act(() => sidebarTakeover.set(null))
  expect(sidebar.width).toBe(280)
  layOver("list")
  expect(sidebar.width).toBe(333)
})

it("lets content dragged too wide take the center, and gives it back at the last width that fit", () => {
  open(1440)
  layOver("content")
  act(() => sidebar.setWidth(700))
  act(() => sidebar.setWidth(1200))
  expect(sidebar.isCoveringCenter).toBe(true)
  act(() => { uncoverCenter() })
  expect(sidebar).toMatchObject({ isCoveringCenter: false, collapsed: false, width: 700 })
})

it("shows content or the center, never both, in a window too narrow for them", () => {
  open(700)
  layOver("content")
  expect(sidebar.isCoveringCenter).toBe(true)
  act(() => { uncoverCenter() })
  expect(sidebar).toMatchObject({ isCoveringCenter: false, collapsed: true })
})

it("closes content pulled off a center it has no room beside, and keeps its width for a wider window", () => {
  open(560)
  layOver("content")
  const shareBefore = readDeviceSetting(DEVICE_SETTINGS.sidebarContentShare)
  act(() => sidebar.setWidth(sidebar.maxWidth!))
  expect(sidebar).toMatchObject({ isCoveringCenter: false, collapsed: true })
  expect(readDeviceSetting(DEVICE_SETTINGS.sidebarContentShare)).toBe(shareBefore)
})

it("never lets a list take the center", () => {
  open(700)
  layOver("list")
  expect(sidebar.isCoveringCenter).toBe(false)
  expect(leftCover.get()).toBeNull()
})

it("narrows content when the chat beside it needs more room", () => {
  open(1000)
  layOver("content")
  act(() => sidebar.setWidth(500))
  const needsBefore = centerNeeds.get()
  act(() => centerNeeds.set(600))
  expect(sidebar).toMatchObject({ isCoveringCenter: false, width: 380 })
  act(() => centerNeeds.set(needsBefore))
  expect(sidebar.width).toBe(500)
})
