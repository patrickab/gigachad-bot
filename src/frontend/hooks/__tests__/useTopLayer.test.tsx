// An open menu lies in the browser's top layer and goes back to its own place once closed.
import { fireEvent, render, screen } from "@testing-library/react"
import { useRef, useState } from "react"
import { afterEach, expect, it, vi } from "vitest"
import { useTopLayer } from "@/hooks/useTopLayer"

function Menu() {
  const ref = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  useTopLayer(ref, open)
  return <div ref={ref} data-testid="wrapper"><button type="button" onClick={() => setOpen(!open)}>Open</button><ul data-testid="menu" style={{ position: "absolute", top: 30 }} /></div>
}

afterEach(() => {
  vi.restoreAllMocks()
  Reflect.deleteProperty(HTMLElement.prototype, "showPopover")
})

it("lifts the menu at its place under the trigger and puts it back", () => {
  const showPopover = vi.fn()
  Object.defineProperty(HTMLElement.prototype, "showPopover", { configurable: true, value: showPopover })
  vi.spyOn(HTMLElement.prototype, "offsetParent", "get").mockImplementation(() => screen.getByTestId("wrapper"))
  vi.spyOn(HTMLElement.prototype, "offsetTop", "get").mockReturnValue(30)
  render(<Menu />)
  vi.spyOn(screen.getByTestId("wrapper"), "getBoundingClientRect").mockReturnValue(new DOMRect(200, 100, 40, 24))
  const menu = screen.getByTestId("menu")

  fireEvent.click(screen.getByRole("button"))
  expect(showPopover).toHaveBeenCalledOnce()
  expect(menu).toHaveStyle({ position: "fixed", top: "130px", left: "200px" })

  fireEvent.click(screen.getByRole("button"))
  expect(menu).not.toHaveAttribute("popover")
  expect(menu).toHaveStyle({ position: "absolute", top: "30px" })
})
