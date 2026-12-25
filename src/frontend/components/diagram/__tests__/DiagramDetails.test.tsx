// What the diagram and a form in the details keep across layouts and opening, and what closes the panel.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { DiagramDetails } from "@/components/diagram/DiagramDetails"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { StyledSelect } from "@/components/ui/StyledSelect"

const WIDE_PX = 1200
const NARROW_PX = 380

// jsdom has no layout: every element gets this box, and its observers hear of a change through resizeTo
let boxWidth = WIDE_PX
const boxObservers = new Set<ResizeObserverCallback>()

class FakeResizeObserver implements ResizeObserver {
  constructor(private readonly callback: ResizeObserverCallback) {}
  observe() { boxObservers.add(this.callback) }
  unobserve() {}
  disconnect() { boxObservers.delete(this.callback) }
}

const resizeTo = (width: number) => act(() => {
  boxWidth = width
  const entry = { contentRect: { width, height: 600 } } as ResizeObserverEntry
  boxObservers.forEach((callback) => callback([entry], {} as ResizeObserver))
})

beforeEach(() => {
  boxWidth = WIDE_PX
  vi.stubGlobal("ResizeObserver", FakeResizeObserver)
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(() => boxWidth)
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(600)
})

afterEach(() => {
  boxObservers.clear()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const onClose = vi.fn()
beforeEach(() => onClose.mockReset())

const view = (isOpen: boolean) => (
  <DiagramDetails label="Card details" title="A card" onClose={onClose} details={isOpen ? <input aria-label="Reason" /> : null}>
    <div tabIndex={0} aria-label="Diagram"><input aria-label="Card text" /></div>
  </DiagramDetails>
)

const field = (label: string) => screen.getByLabelText<HTMLInputElement>(label)

it("keeps the diagram's and the form's state across the breakpoint, closing and reopening", () => {
  const { rerender } = render(view(true))
  const cardText = field("Card text")
  const reason = field("Reason")
  fireEvent.change(cardText, { target: { value: "typed in the diagram" } })
  fireEvent.change(reason, { target: { value: "typed in the form" } })

  const steps = [
    () => resizeTo(NARROW_PX),
    () => rerender(view(false)),
    () => resizeTo(WIDE_PX),
    () => rerender(view(true)),
    () => resizeTo(NARROW_PX),
  ]
  for (const step of steps) {
    step()
    expect(field("Card text")).toBe(cardText)
    expect(field("Reason")).toBe(reason)
  }
  expect(cardText.value).toBe("typed in the diagram")
  expect(reason.value).toBe("typed in the form")
})

it.each([
  ["Escape in the details", () => fireEvent.keyDown(field("Reason"), { key: "Escape" })],
  ["Escape in the diagram", () => fireEvent.keyDown(screen.getByLabelText("Diagram"), { key: "Escape" })],
  ["the close button", () => fireEvent.click(screen.getByRole("button", { name: "Close details" }))],
])("closes on %s", (_, close) => {
  render(view(true))
  close()
  expect(onClose).toHaveBeenCalledOnce()
})

describe("Escape with a menu open", () => {
  const kinds = [{ value: "system", label: "system" }, { value: "item", label: "Item" }]
  function Popover() {
    return <PillPopover popover={usePillPopover()} triggerLabel="Menu" triggerContent="Menu" label="Choices" portal="trigger"><button type="button">Item</button></PillPopover>
  }
  const controls = {
    menu: <MenuPopover trigger={(open, toggle) => <button type="button" aria-expanded={open} onClick={toggle}>Menu</button>}>
      {(open) => open && <div role="menu"><button type="button">Item</button></div>}
    </MenuPopover>,
    "select list": <StyledSelect ariaLabel="Menu" options={kinds} value="system" onChange={() => {}} />,
    "portaled popover": <Popover />,
  }
  type Control = keyof typeof controls

  it.each<[Control, "panel" | "diagram"]>([
    ["menu", "panel"], ["menu", "diagram"],
    ["select list", "panel"], ["select list", "diagram"],
    ["portaled popover", "panel"], ["portaled popover", "diagram"],
  ])("closes only the %s in the %s, the next Escape the panel", (control, place) => {
    render(
      <DiagramDetails label="Card details" onClose={onClose} details={<div>{place === "panel" && controls[control]}</div>}>
        <div tabIndex={0}>{place === "diagram" && controls[control]}</div>
      </DiagramDetails>,
    )
    const trigger = screen.getByRole("button", { name: "Menu" })
    fireEvent.click(trigger)
    const item = screen.getByText("Item").closest("button")!
    item.focus()

    fireEvent.keyDown(item, { key: "Escape" })
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    expect(onClose).not.toHaveBeenCalled()

    fireEvent.keyDown(document.activeElement!, { key: "Escape" })
    expect(onClose).toHaveBeenCalledOnce()
  })
})

it("keeps the focus in the panel when other details replace the focused control", () => {
  const detailsOf = (item: string) => (
    <DiagramDetails label="Card details" onClose={onClose} details={<button key={item} type="button">Leave {item}</button>}><div /></DiagramDetails>
  )
  const { rerender } = render(detailsOf("a"))
  screen.getByRole("button", { name: "Leave a" }).focus()
  rerender(detailsOf("b"))
  expect(screen.getByRole("complementary", { name: "Card details" }).contains(document.activeElement)).toBe(true)
})

it.each([
  ["starts at the top for another item", { id: "b", state: "running" }, 0],
  ["stays where it was scrolled on a live update of the same item", { id: "a", state: "done" }, 120],
])("%s", (_, next, expectedScrollTop) => {
  const detailsOf = ({ id, state }: { id: string; state: string }) => (
    <DiagramDetails label="Card details" onClose={onClose} details={<p key={id}>{id} {state}</p>}><div /></DiagramDetails>
  )
  const scrollerOf = (text: string) => screen.getByText(text).closest(".overflow-y-auto")!
  const { rerender } = render(detailsOf({ id: "a", state: "running" }))
  scrollerOf("a running").scrollTop = 120
  rerender(detailsOf(next))
  expect(scrollerOf(`${next.id} ${next.state}`).scrollTop).toBe(expectedScrollTop)
})

it("leaves Escape alone while closed", () => {
  render(view(false))
  fireEvent.keyDown(screen.getByLabelText("Diagram"), { key: "Escape" })
  expect(onClose).not.toHaveBeenCalled()
})

it("returns the focus to the diagram when the panel closes under it", () => {
  const { rerender } = render(view(true))
  field("Reason").focus()
  rerender(view(false))
  expect(document.activeElement).toBe(screen.getByLabelText("Diagram"))
})

it("gives the focus to what `focusAfterClose` names instead of the item focused last, and to that one while it names nothing", () => {
  const viewNaming = (isOpen: boolean, label: string) => (
    <DiagramDetails label="Card details" onClose={onClose} details={isOpen ? <button type="button">Follow link</button> : null}
      focusAfterClose={(diagram) => diagram.querySelector<HTMLElement>(`[aria-label="${label}"]`)}>
      <button type="button" aria-label="First card" /><button type="button" aria-label="Linked card" />
    </DiagramDetails>
  )
  const focusedAfterClosing = (label: string) => {
    const { rerender, unmount } = render(viewNaming(true, label))
    screen.getByRole("button", { name: "First card" }).focus()
    screen.getByRole("button", { name: "Follow link" }).focus()
    rerender(viewNaming(false, label))
    const focusedLabel = document.activeElement?.getAttribute("aria-label")
    unmount()
    return focusedLabel
  }
  expect(["Linked card", "Gone card"].map(focusedAfterClosing)).toEqual(["Linked card", "First card"])
})
