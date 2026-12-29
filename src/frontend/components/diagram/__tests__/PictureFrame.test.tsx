/** Tests of `PictureFrame`: its size in a text, and whom the wheel belongs to. */
import { fireEvent, render } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { PictureFrame } from "../PictureFrame"
import { PictureHost } from "../PictureHost"

const FRAME_WIDTH = 800
const SMALL = { x: 0, y: 0, width: 400, height: 100 }
const LARGE = { x: 0, y: -500, width: 1600, height: 1000 }

function drawn(bounds: typeof SMALL) {
  const { container } = render(<PictureFrame source="s" bounds={bounds}><i /></PictureFrame>)
  const frame = container.querySelector<HTMLElement>(".gc-diagram")!
  return { frame, layer: frame.firstElementChild as HTMLElement }
}

/** Whether the page around the diagram still gets the wheel. */
const scrollsPage = (frame: HTMLElement, init: WheelEventInit) => fireEvent.wheel(frame, { deltaY: 40, ...init })

beforeEach(() => {
  vi.stubGlobal("matchMedia", () => ({ matches: false }))
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(FRAME_WIDTH)
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockImplementation(function (this: HTMLElement) { return parseInt(this.style.height) || 0 })
})
afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe("PictureFrame", () => {
  it("shows a small picture at its natural size", () => {
    const { frame, layer } = drawn(SMALL)
    expect(frame.style.height).toBe("100px")
    expect(layer.style.transform).toBe("translate(200px, 0px) scale(1)")
  })

  it("starts a large picture whole within the width", () => {
    const { frame, layer } = drawn(LARGE)
    expect(frame.style.height).toBe("500px")
    expect(layer.style.transform).toBe("translate(0px, 250px) scale(0.5)")
    expect(frame).toHaveAttribute("data-whole")
  })

  it.each([[true, "", false], [false, "500px", true]])("takes its host's height and the wheel at once only where the host is filled (%s)", (isFilled, height, isPageScrolled) => {
    const { container } = render(<PictureHost isFilled={isFilled}><PictureFrame source="s" bounds={LARGE}><i /></PictureFrame></PictureHost>)
    const frame = container.querySelector<HTMLElement>(".gc-diagram")!
    expect(frame.style.height).toBe(height)
    expect(scrollsPage(frame, {})).toBe(isPageScrolled)
  })

  it("leaves the wheel to the page until a click, and gives it back on Escape and a press outside", () => {
    const { frame } = drawn(LARGE)
    expect(scrollsPage(frame, {})).toBe(true)
    fireEvent.click(frame)
    expect(scrollsPage(frame, {})).toBe(false)
    fireEvent.keyDown(document.body, { key: "Escape" })
    expect(scrollsPage(frame, {})).toBe(true)
    fireEvent.click(frame)
    fireEvent.pointerDown(document.body)
    expect(scrollsPage(frame, {})).toBe(true)
  })

  it("zooms with ctrl at any time, and a double click shows it whole again", () => {
    const { frame, layer } = drawn(LARGE)
    const fitted = layer.style.transform
    expect(scrollsPage(frame, { deltaY: -40, ctrlKey: true })).toBe(false)
    expect(layer.style.transform).not.toBe(fitted)
    fireEvent.doubleClick(frame)
    expect(layer.style.transform).toBe(fitted)
  })

  it("keeps the user's view when the picture is drawn anew", () => {
    const { container, rerender } = render(<PictureFrame source="s" bounds={LARGE}><i /></PictureFrame>)
    const frame = container.querySelector<HTMLElement>(".gc-diagram")!
    vi.stubGlobal("matchMedia", () => ({ matches: true }))
    fireEvent.wheel(frame, { deltaY: -40, ctrlKey: true })
    const zoomed = (frame.firstElementChild as HTMLElement).style.transform
    rerender(<PictureFrame source="s" bounds={{ ...LARGE, width: 1200 }}><i /></PictureFrame>)
    expect((frame.firstElementChild as HTMLElement).style.transform).toBe(zoomed)
    vi.unstubAllGlobals()
  })

  it("forgets a press that was released outside", () => {
    // jsdom has no PointerEvent
    vi.stubGlobal("PointerEvent", class extends MouseEvent {
      readonly pointerId: number
      constructor(type: string, init: PointerEventInit = {}) {
        super(type, init)
        this.pointerId = init.pointerId ?? 0
      }
    })
    const { frame, layer } = drawn(LARGE)
    fireEvent.wheel(frame, { deltaY: -40, ctrlKey: true })
    frame.setPointerCapture = vi.fn()
    fireEvent.pointerDown(frame, { pointerId: 1, button: 0, buttons: 1, clientX: 10, clientY: 10 })
    const zoomed = layer.style.transform
    fireEvent.pointerMove(frame, { pointerId: 1, buttons: 0, clientX: 60, clientY: 60 })
    expect(frame.setPointerCapture).not.toHaveBeenCalled()
    expect(layer.style.transform).toBe(zoomed)
    fireEvent.pointerDown(frame, { pointerId: 1, button: 0, buttons: 1, clientX: 10, clientY: 10 })
    fireEvent.pointerMove(frame, { pointerId: 1, buttons: 1, clientX: 60, clientY: 60 })
    expect(frame.setPointerCapture).toHaveBeenCalled()
    vi.unstubAllGlobals()
  })

  it("zooms a huge picture back out until it is whole", () => {
    vi.stubGlobal("matchMedia", () => ({ matches: true }))
    const { frame } = drawn({ x: 0, y: 0, width: 16000, height: 8000 })
    for (let i = 0; i < 20; i++) fireEvent.wheel(frame, { deltaY: -40, ctrlKey: true })
    expect(frame).not.toHaveAttribute("data-whole")
    for (let i = 0; i < 40; i++) fireEvent.wheel(frame, { deltaY: 40, ctrlKey: true })
    expect(frame).toHaveAttribute("data-whole")
    vi.unstubAllGlobals()
  })

  it("glides back on a double click, and moves without a glide afterwards", () => {
    vi.useFakeTimers()
    const { frame, layer } = drawn(LARGE)
    fireEvent.wheel(frame, { deltaY: -40, ctrlKey: true })
    fireEvent.doubleClick(frame)
    expect(layer.style.transition).not.toBe("")
    vi.advanceTimersByTime(300)
    expect(layer.style.transition).toBe("")
    vi.useRealTimers()
  })

  it("fits a picture that arrives after the user already zoomed the empty frame", () => {
    vi.useFakeTimers()
    const { container, rerender } = render(<PictureFrame source="s" bounds={null}><i /></PictureFrame>)
    const frame = container.querySelector<HTMLElement>(".gc-diagram")!
    fireEvent.wheel(frame, { deltaY: -40, ctrlKey: true })
    rerender(<PictureFrame source="s" bounds={LARGE}><i /></PictureFrame>)
    expect(frame).toHaveAttribute("data-whole")
    expect((frame.firstElementChild as HTMLElement).style.transform).toBe("translate(0px, 250px) scale(0.5)")
    vi.advanceTimersByTime(500)
    expect((frame.firstElementChild as HTMLElement).style.transform).toBe("translate(0px, 250px) scale(0.5)")
    vi.useRealTimers()
  })
})
