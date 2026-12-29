import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { isResizing } from "@/components/ui/center"
import { JoinedHalves } from "../JoinedHalves"

afterEach(() => {
  vi.unstubAllGlobals()
  Reflect.deleteProperty(Element.prototype, "setPointerCapture")
})

it("leaves the app usable when the halves part while the seam is held", () => {
  vi.stubGlobal("PointerEvent", class extends MouseEvent {})
  Element.prototype.setPointerCapture = vi.fn()
  render(<JoinedHalves document="document" editor="editor" onTear={() => {}} />)
  fireEvent.pointerDown(screen.getByRole("separator"), { button: 0, pointerId: 1 })
  expect([isResizing.get(), document.body.style.userSelect]).toEqual([true, "none"])
  cleanup()
  expect([isResizing.get(), document.body.style.userSelect]).toEqual([false, ""])
})
