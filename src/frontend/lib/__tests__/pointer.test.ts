import { afterEach, describe, expect, it, vi } from "vitest"
import { capturePointerDrag } from "../pointer"

const POINTER_ID = 7

/** A handle with jsdom's missing pointer capture stubbed, recording which pointer it captured. */
function makeHandle() {
  const handle = document.createElement("div")
  const setPointerCapture = vi.fn()
  handle.setPointerCapture = setPointerCapture
  document.body.append(handle)
  return { handle, setPointerCapture }
}

/** jsdom has no PointerEvent constructor: a MouseEvent carries the coordinates the drags read. */
function pointer(type: string, clientX = 0) {
  return new MouseEvent(type, { clientX }) as PointerEvent
}

function startDrag(pageCursor?: string) {
  const { handle, setPointerCapture } = makeHandle()
  const moves: number[] = []
  const onEnd = vi.fn()
  const stop = capturePointerDrag(handle, POINTER_ID, { onMove: (event) => moves.push(event.clientX), onEnd, pageCursor })
  return { handle, setPointerCapture, moves, onEnd, stop }
}

afterEach(() => {
  document.body.replaceChildren()
  document.body.style.cursor = ""
  document.body.style.userSelect = ""
})

describe("capturePointerDrag", () => {
  it("captures the pointer on the handle and reports its moves", () => {
    const { handle, setPointerCapture, moves } = startDrag()
    handle.dispatchEvent(pointer("pointermove", 10))
    handle.dispatchEvent(pointer("pointermove", 25))
    expect(setPointerCapture).toHaveBeenCalledWith(POINTER_ID)
    expect(moves).toEqual([10, 25])
  })

  it.each([["pointerup"], ["pointercancel"], ["lostpointercapture"]])("ends once on %s and stops reporting moves", (endEvent) => {
    const { handle, moves, onEnd } = startDrag()
    handle.dispatchEvent(pointer(endEvent))
    // A release is followed by the lost capture: the drag still ends only once
    handle.dispatchEvent(pointer("lostpointercapture"))
    handle.dispatchEvent(pointer("pointermove", 40))
    expect(onEnd).toHaveBeenCalledTimes(1)
    expect(moves).toEqual([])
  })

  it("applies the page cursor and selection lock when asked for and restores them on the end", () => {
    const { handle } = startDrag("col-resize")
    expect(document.body.style.cursor).toBe("col-resize")
    expect(document.body.style.userSelect).toBe("none")
    handle.dispatchEvent(pointer("pointerup"))
    expect(document.body.style.cursor).toBe("")
    expect(document.body.style.userSelect).toBe("")
  })

  it("leaves the page alone without a page cursor", () => {
    startDrag()
    expect(document.body.style.cursor).toBe("")
    expect(document.body.style.userSelect).toBe("")
  })

  it("leaves no listener or page style behind when ended early, without calling onEnd", () => {
    const { handle, moves, onEnd, stop } = startDrag("col-resize")
    stop()
    handle.dispatchEvent(pointer("pointermove", 5))
    handle.dispatchEvent(pointer("pointerup"))
    expect(moves).toEqual([])
    expect(onEnd).not.toHaveBeenCalled()
    expect(document.body.style.cursor).toBe("")
    expect(document.body.style.userSelect).toBe("")
  })
})
