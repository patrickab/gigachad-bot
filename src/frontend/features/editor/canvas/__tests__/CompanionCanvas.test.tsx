import { useState } from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { InTopBar } from "@/components/ui/top-bar/TopBarSlots"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { emptyCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { CompanionCanvas, companionScale } from "../CompanionCanvas"

const editor = vi.hoisted(() => ({ isReal: false }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<object>(), canvasEndpoint: (path: string) => path }))
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
vi.mock("../useCollaborativeCanvas", () => ({
  useCollaborativeCanvas: () => {
    const [document, replace] = useState<CanvasDocument>(() => ({
      ...emptyCanvasDoc(),
      attachments: [{ id: "inner", kind: "canvas", title: "Inner", x: 0, y: 0, width: 400 }],
    }))
    return { document, replace, status: "ready", retry: () => {} }
  },
}))
vi.mock("../../canvas/CanvasEditor", async (importOriginal) => {
  const { CollaborativeCanvasEditor } = await importOriginal<typeof import("../CanvasEditor")>()
  return {
    CollaborativeCanvasEditor: (props: React.ComponentProps<typeof CollaborativeCanvasEditor>) => editor.isReal
      ? <CollaborativeCanvasEditor {...props} />
      : <><output>{props.hostScale}</output><InTopBar name="drawing">pens</InTopBar><InTopBar name="view">zoom</InTopBar></>,
  }
})

afterEach(() => { editor.isReal = false; vi.unstubAllGlobals(); vi.restoreAllMocks() })

it("hides the tools while a window fills the canvas, until it is restored or removed", () => {
  editor.isReal = true
  render(<UndoDeleteProvider><CompanionCanvas path="note/ideas.canvas" projectSlug={null} /></UndoDeleteProvider>)
  const bar = document.querySelector("[data-canvas-bar]")
  const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
  expect(bar).toBeVisible()
  click("Expand Inner")
  expect(bar).not.toBeVisible()
  click("Restore Inner")
  expect(bar).toBeVisible()
  click("Expand Inner")
  click("Remove attachment")
  expect(bar).toBeVisible()
})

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

it("shrinks the drawing following its width, and keeps its scale while hidden", () => {
  let resize = () => {}
  vi.stubGlobal("ResizeObserver", class {
    constructor(callback: () => void) { resize = callback }
    observe() {}
    disconnect() {}
  })
  const width = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(675)
  render(<CompanionCanvas path="note/ideas.canvas" projectSlug={null} />)
  const scale = () => screen.getByRole("status").textContent
  expect(scale()).toBe("0.75")
  width.mockReturnValue(450)
  act(() => resize())
  expect(scale()).toBe("0.5")
  width.mockReturnValue(0)
  act(() => resize())
  expect(scale()).toBe("0.5")
})
