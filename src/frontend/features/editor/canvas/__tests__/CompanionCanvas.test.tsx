import { act, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { InTopBar } from "@/components/ui/top-bar/TopBarSlots"
import { CompanionCanvas, companionScale } from "../CompanionCanvas"

vi.mock("@/lib/client", () => ({ canvasEndpoint: (path: string) => path }))
vi.mock("../../canvas/CanvasEditor", () => ({
  CollaborativeCanvasEditor: ({ hostScale }: { hostScale: number }) => <><output>{hostScale}</output><InTopBar name="drawing">pens</InTopBar><InTopBar name="view">zoom</InTopBar></>,
}))

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks() })

it("shows the canvas's tools in pills over the drawing", () => {
  render(<CompanionCanvas path="note/ideas.canvas" projectSlug={null} />)
  const bar = document.querySelector("[data-canvas-bar]")!
  expect(bar).toHaveTextContent("pens")
  expect(bar).toHaveTextContent("zoom")
})

it("is full size from 900 px on and never below half", () => {
  expect([1400, 900, 450, 320].map(companionScale)).toEqual([1, 1, 0.5, 0.5])
  expect(companionScale(630)).toBeCloseTo(0.7)
})

it("shrinks tools and drawing by the same scale, following its width, and keeps it while hidden", () => {
  let resize = () => {}
  vi.stubGlobal("ResizeObserver", class {
    constructor(callback: () => void) { resize = callback }
    observe() {}
    disconnect() {}
  })
  const width = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(675)
  render(<CompanionCanvas path="note/ideas.canvas" projectSlug={null} />)
  const scales = () => [document.querySelector<HTMLElement>("[data-canvas-bar]")!.style.zoom, screen.getByRole("status").textContent]
  expect(scales()).toEqual(["0.75", "0.75"])
  width.mockReturnValue(450)
  act(() => resize())
  expect(scales()).toEqual(["0.5", "0.5"])
  width.mockReturnValue(0)
  act(() => resize())
  expect(scales()).toEqual(["0.5", "0.5"])
})
