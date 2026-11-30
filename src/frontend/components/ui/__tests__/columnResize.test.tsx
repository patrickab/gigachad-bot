import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render } from "@testing-library/react"
import { ResizeEdges, ResizeTopEdge, useColumnWidth, useResizableHeight, useResizableWidth, type ResizableHeight, type ResizableWidth } from "../columnResize"

const BOX: ResizableWidth = { storageKey: "test-width", boxSelector: "[data-box]", defaultPx: 600, minPx: 300 }

const stored = new Map<string, string>()

beforeEach(() => {
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
})

/** jsdom has no `PointerEvent`: a mouse event of a pointer type keeps `clientX`. */
const pointer = (type: string, clientX: number) => new MouseEvent(type, { bubbles: true, clientX })

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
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
    fireEvent(window, pointer("pointermove", clientX))
    expect(stored.get(BOX.storageKey)).toBe(expected)
    expect(box().style.maxWidth).toBe(`${expected}px`)
  })

  it("stops storing after the drag ends", () => {
    givenLayout()
    render(<Harness />)
    fireEvent(strip("right"), pointer("pointerdown", 500))
    fireEvent(window, pointer("pointermove", 550))
    fireEvent(window, pointer("pointerup", 0))
    fireEvent(window, pointer("pointermove", 600))
    expect(stored.get(BOX.storageKey)).toBe("700")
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

const HEIGHT_BOX: ResizableHeight = { storageKey: "test-height", boxSelector: "[data-hbox]", minPx: 96, maxViewportShare: 0.8 }

function HeightHarness() {
  const { maxHeight, startResize } = useResizableHeight(HEIGHT_BOX)
  return (
    <div data-hbox="" className="relative" data-max={maxHeight === null ? "null" : maxHeight}>
      <ResizeTopEdge onResizeStart={startResize} />
    </div>
  )
}

const hbox = () => document.querySelector<HTMLElement>("[data-hbox]")!
const pointerY = (type: string, clientY: number) => new MouseEvent(type, { bubbles: true, clientY })

describe("useResizableHeight", () => {
  it.each([
    [null, "null"],
    ["abc", "null"],
    ["50", "null"],
    ["450", "450"],
  ])("given stored %s, maxHeight is %s", (value, expected) => {
    if (value !== null) stored.set(HEIGHT_BOX.storageKey, value)
    render(<HeightHarness />)
    expect(hbox().dataset.max).toBe(expected)
  })

  it("drags by the upper edge within the limits and stops on pointerup", () => {
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(300)
    vi.stubGlobal("innerHeight", 1000)
    render(<HeightHarness />)
    fireEvent(hbox().querySelector("[aria-hidden]")!, pointerY("pointerdown", 500))
    const moveTo = (y: number) => {
      fireEvent(window, pointerY("pointermove", y))
      return stored.get(HEIGHT_BOX.storageKey)
    }
    expect(moveTo(400)).toBe("400")
    expect(moveTo(-5000)).toBe("800")
    expect(moveTo(5000)).toBe("96")
    fireEvent(window, pointerY("pointerup", 5000))
    expect(moveTo(0)).toBe("96")
  })
})
