// How far a canvas runs on under the sidebars beside it, on elements laid out by hand (jsdom has no layout).
import { renderHook } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { useSidebarInsets } from "../WorkspaceSurface"

// The views the surface can show, most of what this file would import; the insets need none of them
vi.mock("@/features/pi/PiTab", () => ({}))
vi.mock("@/features/pi/PiTopBar", () => ({}))
vi.mock("@/features/settings/ModelDropdown", () => ({}))
vi.mock("@/components/content/LaTeXMarkdown", () => ({}))

beforeEach(() => vi.stubGlobal("ResizeObserver", class {
  constructor(private readonly update: () => void) {}
  observe() { this.update() }
  disconnect() {}
}))
afterEach(() => vi.unstubAllGlobals())

/** `element` laid out at `box` (jsdom has no layout). */
function place(element: HTMLElement, box: { offsetLeft?: number; offsetWidth?: number; clientWidth?: number }) {
  for (const [key, value] of Object.entries(box)) Object.defineProperty(element, key, { value, configurable: true })
  return element
}

/** A tab's main area with its surface, between a sidebar left of the tab stack and a file panel. */
function renderSurface(runsUnderSidebars: boolean) {
  const stack = place(document.createElement("div"), { offsetLeft: 300 })
  stack.setAttribute("data-tab-stack", "")
  const tab = place(document.createElement("div"), { clientWidth: 1000 })
  const main = place(document.createElement("main"), { offsetLeft: 20, offsetWidth: 640 })
  const surface = document.createElement("div")
  // The app wraps the surface, e.g. in the stage that can cover it
  const wrapper = place(document.createElement("div"), { offsetLeft: 0, offsetWidth: 640 })
  wrapper.append(surface)
  main.append(wrapper)
  tab.append(main)
  stack.append(tab)
  const surfaceRef = { current: surface }
  const hook = renderHook((isUnder: boolean) => useSidebarInsets(surfaceRef, isUnder), { initialProps: runsUnderSidebars })
  return { main, surface, showSurface: hook.rerender }
}

it("extends the surface left to the app's edge, past the tab stack the sidebar sits beside, and right to the tab's edge", () => {
  const { main, surface } = renderSurface(true)

  expect(surface.style.left).toBe("-320px")
  expect(surface.style.right).toBe("-340px")
  expect(main.getAttribute("style")).toBeNull()
})

it("writes nothing for a surface beside the sidebars", () => {
  const { main, surface } = renderSurface(false)

  expect(surface.getAttribute("style")).toBeNull()
  expect(main.getAttribute("style")).toBeNull()
})

it("follows a tab changing between a canvas and another surface", () => {
  const { surface, showSurface } = renderSurface(true)

  showSurface(false)
  expect([surface.style.left, surface.style.right]).toEqual(["", ""])

  showSurface(true)
  expect([surface.style.left, surface.style.right]).toEqual(["-320px", "-340px"])
})
