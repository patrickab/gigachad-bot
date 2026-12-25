// Tests the dragged column width (`../columnResize`): what is stored, and when a drag starts and ends.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render } from "@testing-library/react"
import { ResizeEdges, useColumnWidth, useResizableWidth, type ResizableWidth } from "../columnResize"

const BOX: ResizableWidth = { storageKey: "test-width", boxSelector: "[data-box]", defaultPx: 600, minPx: 300 }

const stored = new Map<string, string>()

beforeEach(() => {
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
  // jsdom has no pointer capture
  HTMLElement.prototype.setPointerCapture = () => {}
})

/** jsdom has no `PointerEvent`: a mouse event of a pointer type keeps `clientX` and `button`. */
const pointer = (type: string, clientX: number, button = 0) => new MouseEvent(type, { bubbles: true, clientX, button })

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  Reflect.deleteProperty(HTMLElement.prototype, "setPointerCapture")
  stored.clear()
})

function Harness() {
  const { width, startResize } = useResizableWidth(BOX)
  return (
    <div>
      <div data-box="" className="relative" style={{ maxWidth: width }}>
        <ResizeEdges onResizeStart={startResize} />
      </div>
    </div>
  )
}

function ChatColumnHarness() {
  const { width } = useColumnWidth()
  return <div data-chat-column="" style={{ maxWidth: width }} />
}

const box = () => document.querySelector<HTMLElement>("[data-box]")!
const strip = (side: "left" | "right") => box().querySelectorAll(":scope > [aria-hidden=\"true\"]")[side === "left" ? 0 : 1]

function givenLayout() {
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(600)
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(1000)
}

describe("useResizableWidth", () => {
  it.each([
    [null, "600px"],
    ["abc", "600px"],
    ["200", "600px"],
    ["450", "450px"],
  ])("given stored %s, the box is %s wide", (value, expected) => {
    if (value !== null) stored.set(BOX.storageKey, value)
    render(<Harness />)
    expect(box().style.maxWidth).toBe(expected)
  })

  it.each([
    ["right", 550, "700"],
    ["left", 450, "700"],
    ["right", 900, "1000"],
    ["right", 100, "300"],
  ] as const)("dragging the %s strip to %i stores %s", (side, clientX, expected) => {
    givenLayout()
    render(<Harness />)
    fireEvent(strip(side), pointer("pointerdown", 500))
    fireEvent(strip(side), pointer("pointermove", clientX))
    expect(stored.get(BOX.storageKey)).toBe(expected)
    expect(box().style.maxWidth).toBe(`${expected}px`)
  })

  it.each(["pointerup", "pointercancel"])("stops following the pointer after %s on the strip", (endEvent) => {
    givenLayout()
    render(<Harness />)
    const handle = strip("right")
    fireEvent(handle, pointer("pointerdown", 500))
    fireEvent(handle, pointer("pointermove", 550))
    fireEvent(handle, pointer(endEvent, 550))
    fireEvent(handle, pointer("pointermove", 600))
    expect(stored.get(BOX.storageKey)).toBe("700")
  })

  it("starts no drag on a right click", () => {
    givenLayout()
    render(<Harness />)
    fireEvent(strip("right"), pointer("pointerdown", 500, 2))
    fireEvent(strip("right"), pointer("pointermove", 550))
    expect(stored.has(BOX.storageKey)).toBe(false)
  })

  it("ends a running drag on unmount", () => {
    givenLayout()
    const { unmount } = render(<Harness />)
    const handle = strip("right")
    fireEvent(handle, pointer("pointerdown", 500))
    unmount()
    fireEvent(handle, pointer("pointermove", 550))
    expect(stored.has(BOX.storageKey)).toBe(false)
  })
})

describe("useColumnWidth", () => {
  it.each([
    [null, "960px"],
    ["500", "960px"],
    ["1200", "1200px"],
  ])("given stored %s, the column is %s wide", (value, expected) => {
    if (value !== null) stored.set("chat-column-width", value)
    render(<ChatColumnHarness />)
    expect(document.querySelector<HTMLElement>("[data-chat-column]")!.style.maxWidth).toBe(expected)
  })
})
