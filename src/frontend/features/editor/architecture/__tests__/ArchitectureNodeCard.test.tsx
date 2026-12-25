// An architecture card changes its own size only for its user: diagrams must open exactly as they were saved,
// and an edited text is saved once, with the size it needs.
import { act, fireEvent, render, screen } from "@testing-library/react"
import type { NodeProps } from "@xyflow/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { GraphFlowNode, NodePatch } from "@/features/editor/architecture/architectureFlow"
import { ArchitectureNodeCard } from "@/features/editor/architecture/ArchitectureNodeCard"

const flowState = vi.hoisted(() => ({ transform: [0, 0, 1], triggerNodeChanges: vi.fn() }))
vi.mock("@xyflow/react", () => ({
  useStore: (select: (state: typeof flowState) => unknown) => select(flowState),
  Handle: () => null,
  NodeResizer: () => null,
  Position: { Top: "top", Left: "left", Right: "right", Bottom: "bottom" },
}))

const TEXT_SIZE = { width: 150, height: 210 }
const nextFrames = () => act(() => new Promise((resolve) => setTimeout(resolve, 50)))

beforeEach(() => {
  // jsdom lays nothing out: every element says it needs more room than the card below has.
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(TEXT_SIZE.width)
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(TEXT_SIZE.height)
})
afterEach(() => { vi.restoreAllMocks() })

it("leaves a card too small for its text alone until the user edits the text, then reports text and size once on leaving", async () => {
  const onChange = vi.fn<(id: string, patch: NodePatch) => void>()
  const data: GraphFlowNode["data"] = {
    id: "shop", title: "A title that needs several lines", bullets: ["takes orders", "charges the customer"], kind: "system", kinds: [],
    parent: null, compound: false, position: { x: 0, y: 0 }, width: 100, height: 60, onChange,
  }
  const card = (selected: boolean) => <ArchitectureNodeCard {...{ id: "shop", data, selected } as NodeProps<GraphFlowNode>} />

  const { rerender } = render(card(false))
  await nextFrames()
  rerender(card(true))
  await nextFrames()
  fireEvent.click(screen.getByRole("button", { name: "Edit node title" }))
  await nextFrames()
  expect(onChange).not.toHaveBeenCalled()

  const title = screen.getByRole("textbox", { name: "Node title" })
  fireEvent.change(title, { target: { value: "A title that needs even" } })
  await nextFrames()
  fireEvent.change(title, { target: { value: "A title that needs even more lines" } })
  await nextFrames()
  expect(onChange).not.toHaveBeenCalled()
  expect(flowState.triggerNodeChanges).toHaveBeenLastCalledWith([expect.objectContaining({ id: "shop", dimensions: { width: 152, height: 216 } })])

  fireEvent.blur(title)
  await nextFrames()
  expect(onChange).toHaveBeenCalledExactlyOnceWith("shop", { title: "A title that needs even more lines", bullets: data.bullets, width: 152, height: 216 })
})

it("changes the model not once while a title outgrows its card letter by letter, and once with title and size on leaving", async () => {
  const LETTER_WIDTH = 8
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(function (this: HTMLElement) {
    return (this.querySelector(".architecture-card-title")?.textContent?.length ?? 0) * LETTER_WIDTH
  })
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(40)
  const onChange = vi.fn<(id: string, patch: NodePatch) => void>()
  // 24 letters fill the card's width
  const data: GraphFlowNode["data"] = {
    id: "shop", title: "a".repeat(24), bullets: [], kind: "system", kinds: [],
    parent: null, compound: false, position: { x: 0, y: 0 }, width: 200, height: 64, onChange,
  }
  render(<ArchitectureNodeCard {...{ id: "shop", data, selected: true } as NodeProps<GraphFlowNode>} />)
  fireEvent.click(screen.getByRole("button", { name: "Edit node title" }))
  const title = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Node title" })

  for (let letterCount = 25; letterCount <= 44; letterCount++) {
    fireEvent.change(title, { target: { value: "a".repeat(letterCount) } })
    await nextFrames()
  }
  expect(onChange).not.toHaveBeenCalled()
  expect(flowState.triggerNodeChanges).toHaveBeenLastCalledWith([expect.objectContaining({ dimensions: { width: 360, height: 64 } })])

  act(() => title.blur())
  expect(onChange).toHaveBeenCalledExactlyOnceWith("shop", { title: "a".repeat(44), bullets: [], width: 360, height: 64 })
})

it("saves the height of the text that remains when Enter on an empty bullet ends the edit", () => {
  const LINE_HEIGHT = 16
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function (this: HTMLElement) {
    return this.querySelectorAll('[aria-label="Node bullet"]').length * LINE_HEIGHT
  })
  const onChange = vi.fn<(id: string, patch: NodePatch) => void>()
  const data: GraphFlowNode["data"] = {
    id: "shop", title: "Shop", bullets: ["takes orders"], kind: "system", kinds: [],
    parent: null, compound: false, position: { x: 0, y: 0 }, width: 200, height: 8, onChange,
  }
  render(<ArchitectureNodeCard {...{ id: "shop", data, selected: true } as NodeProps<GraphFlowNode>} />)

  const first = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Node bullet" })
  act(() => first.focus())
  fireEvent.change(first, { target: { value: "takes all orders" } })
  first.setSelectionRange(first.value.length, first.value.length)
  fireEvent.keyDown(first, { key: "Enter" })
  fireEvent.keyDown(screen.getAllByRole("textbox", { name: "Node bullet" })[1], { key: "Enter" })

  // One line of text and the card's borders, on the grid of 8
  expect(onChange).toHaveBeenCalledExactlyOnceWith("shop", { title: "Shop", bullets: ["takes all orders"], width: 200, height: 24 })
})
