// The rubber band at a sidebar's edge: when it snaps over the center, when it lets go, and what a drag leaves behind.
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { isResizing, SNAP_IN_PX, SNAP_OUT_PX } from "../center"
import { SidePanel } from "../SidePanel"

const WIDEST_PX = 500
const COVERING_PX = 900
const onWidthChange = vi.fn()

beforeEach(() => {
  onWidthChange.mockClear()
  // jsdom has no PointerEvent: without it a drag never sees its button and place
  vi.stubGlobal("PointerEvent", class extends MouseEvent {})
  Element.prototype.setPointerCapture = vi.fn()
})
afterEach(() => {
  vi.unstubAllGlobals()
  Reflect.deleteProperty(Element.prototype, "setPointerCapture")
})

/** Holds the edge of a left sidebar `width` wide, answers how to pull it by `px` from there and let go. */
function hold(width: number) {
  render(<SidePanel side="left" open width={width} maxWidth={WIDEST_PX} onWidthChange={onWidthChange}>content</SidePanel>)
  const edge = screen.getByRole("separator")
  fireEvent.pointerDown(edge, { button: 0, pointerId: 1, clientX: 0 })
  return { pull: (px: number) => fireEvent.pointerMove(edge, { pointerId: 1, clientX: px }), release: () => fireEvent.pointerUp(edge, { pointerId: 1 }) }
}

it.each([
  ["snaps over the center while still held", WIDEST_PX, SNAP_IN_PX, WIDEST_PX + 1],
  ["is pulled off the center while still held", COVERING_PX, -SNAP_OUT_PX, WIDEST_PX],
])("%s", (_case, width, px, reported) => {
  const { pull } = hold(width)
  pull(px - Math.sign(px))
  expect(onWidthChange).not.toHaveBeenCalled()
  pull(px)
  expect(onWidthChange).toHaveBeenCalledExactlyOnceWith(reported)
  expect(isResizing.get()).toBe(false)
})

it.each([
  ["beside the center", WIDEST_PX, SNAP_IN_PX - 1, WIDEST_PX],
  ["over the center", COVERING_PX, 1 - SNAP_OUT_PX, COVERING_PX],
])("springs back %s when let go before it snaps", (_case, width, px, kept) => {
  const { pull, release } = hold(width)
  pull(px)
  release()
  expect(onWidthChange).toHaveBeenCalledExactlyOnceWith(kept)
})

it("ends a drag it is taken away from", () => {
  hold(WIDEST_PX)
  expect([isResizing.get(), document.body.style.userSelect]).toEqual([true, "none"])
  cleanup()
  expect([isResizing.get(), document.body.style.userSelect]).toEqual([false, ""])
})
