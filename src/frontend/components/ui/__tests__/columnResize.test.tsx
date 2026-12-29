import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render } from "@testing-library/react"
import { ResizeEdges, useColumnWidth } from "../columnResize"

const STORAGE_KEY = "chat-column-width"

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

function ChatColumn() {
  const { width, startResize } = useColumnWidth()
  return (
    <div>
      <div data-chat-column="" className="relative" style={{ maxWidth: width }}>
        <ResizeEdges onResizeStart={startResize} />
      </div>
    </div>
  )
}

const column = () => document.querySelector<HTMLElement>("[data-chat-column]")!
const strip = (side: "left" | "right") => column().querySelectorAll(":scope > [aria-hidden=\"true\"]")[side === "left" ? 0 : 1]

function givenLayout() {
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(1000)
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(1600)
}

describe("useColumnWidth", () => {
  it.each([
    [null, "960px"],
    ["abc", "960px"],
    ["500", "960px"],
    ["1200", "1200px"],
  ])("given stored %s, the column is %s wide", (value, expected) => {
    if (value !== null) stored.set(STORAGE_KEY, value)
    render(<ChatColumn />)
    expect(column().style.maxWidth).toBe(expected)
  })

  it.each([
    ["right", 550, "1100"],
    ["left", 450, "1100"],
    ["right", 900, "1600"],
    ["right", 100, "960"],
  ] as const)("dragging the %s strip to %i stores %s", (side, clientX, expected) => {
    givenLayout()
    render(<ChatColumn />)
    fireEvent(strip(side), pointer("pointerdown", 500))
    fireEvent(strip(side), pointer("pointermove", clientX))
    expect(stored.get(STORAGE_KEY)).toBe(expected)
    expect(column().style.maxWidth).toBe(`${expected}px`)
  })

  it.each(["pointerup", "pointercancel"])("stops following the pointer after %s on the strip", (endEvent) => {
    givenLayout()
    render(<ChatColumn />)
    const handle = strip("right")
    fireEvent(handle, pointer("pointerdown", 500))
    fireEvent(handle, pointer("pointermove", 550))
    fireEvent(handle, pointer(endEvent, 550))
    fireEvent(handle, pointer("pointermove", 600))
    expect(stored.get(STORAGE_KEY)).toBe("1100")
  })

  it("starts no drag on a right click", () => {
    givenLayout()
    render(<ChatColumn />)
    fireEvent(strip("right"), pointer("pointerdown", 500, 2))
    fireEvent(strip("right"), pointer("pointermove", 550))
    expect(stored.has(STORAGE_KEY)).toBe(false)
  })

  it("ends a running drag on unmount", () => {
    givenLayout()
    const { unmount } = render(<ChatColumn />)
    const handle = strip("right")
    fireEvent(handle, pointer("pointerdown", 500))
    unmount()
    fireEvent(handle, pointer("pointermove", 550))
    expect(stored.has(STORAGE_KEY)).toBe(false)
  })
})
