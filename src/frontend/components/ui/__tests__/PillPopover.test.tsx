import { fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { centredPanelLeft, PillPopover, usePillPopover } from "@/components/ui/PillPopover"

function Popover({ onClose }: { onClose: () => void }) {
  const popover = usePillPopover(onClose)
  return <PillPopover popover={popover} triggerLabel="Model" triggerContent="Model" label="Models">content</PillPopover>
}

type Spy = { mock: { calls: unknown[][] } }

/** How many mousedown and keydown listeners the document has now, by the spies on adding and removing them. */
function documentListeners(add: Spy, remove: Spy) {
  const count = (spy: Spy) => spy.mock.calls.filter(([type]) => type === "mousedown" || type === "keydown").length
  return count(add) - count(remove)
}

afterEach(() => vi.restoreAllMocks())

describe("usePillPopover", () => {
  it("listens to the document only while open", () => {
    const add = vi.spyOn(document, "addEventListener")
    const remove = vi.spyOn(document, "removeEventListener")
    const onClose = vi.fn()
    render(<Popover onClose={onClose} />)
    expect(documentListeners(add, remove)).toBe(0)
    fireEvent.mouseDown(document.body)
    fireEvent.keyDown(document, { key: "Escape" })
    expect(onClose).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole("button", { name: "Model" }))
    expect(documentListeners(add, remove)).toBe(1)

    fireEvent.click(screen.getByRole("button", { name: "Model" }))
    expect(documentListeners(add, remove)).toBe(0)
  })

  it("closes on an outside press and on Escape while open", () => {
    const onClose = vi.fn()
    render(<Popover onClose={onClose} />)
    const trigger = screen.getByRole("button", { name: "Model" })
    fireEvent.click(trigger)
    fireEvent.mouseDown(document.body)
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(trigger).toHaveAttribute("aria-expanded", "false")

    fireEvent.click(trigger)
    fireEvent.keyDown(document, { key: "Escape" })
    expect(onClose).toHaveBeenCalledTimes(2)
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })
})

describe("centredPanelLeft", () => {
  it.each([
    ["centres on the anchor", 500, 200, 1000, 400],
    ["clamps to the left edge", 50, 200, 1000, 8],
    ["clamps to the right edge", 980, 200, 1000, 792],
  ])("%s", (_name, anchorCenter, panelWidth, viewportWidth, left) => {
    expect(centredPanelLeft(anchorCenter, panelWidth, viewportWidth, 8)).toBe(left)
  })
})

describe("a panel anchored around its trigger", () => {
  function Anchored() {
    return <PillPopover popover={usePillPopover()} triggerLabel="Cost" triggerContent="Cost" label="Agents" portal="trigger" align="center" anchor="[data-box]">content</PillPopover>
  }

  it("lies centred above the matching element, not the trigger", () => {
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      return this.hasAttribute("data-box") ? new DOMRect(200, 500, 400, 100) : new DOMRect(560, 560, 40, 20)
    })
    render(<div data-box><Anchored /></div>)
    fireEvent.click(screen.getByRole("button", { name: "Cost" }))
    // jsdom lays nothing out: a panel without width starts at the anchor's centre
    expect(screen.getByRole("dialog", { name: "Agents" })).toHaveStyle({ left: "400px", bottom: `${window.innerHeight - 500 + 8}px` })
  })
})
