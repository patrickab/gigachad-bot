// Which wheel pans, which zooms and which is left alone, and which also zooms the desktop app.
import { useRef } from "react"
import { render } from "@testing-library/react"
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { useWheelGestures } from "@/hooks/useWheelGestures"
import { createDesktopPlatform } from "@/lib/platform/desktop"

const onPan = vi.fn()
const onZoom = vi.fn()
const isNested = (target: Element) => target.id === "nested"

function Surface() {
  const boxRef = useRef<HTMLDivElement>(null)
  useWheelGestures(boxRef, { ignoreTarget: isNested, onPan, onZoom })
  return <div ref={boxRef}><div id="own" /><div id="nested" /></div>
}

function DisabledSurface() {
  const boxRef = useRef<HTMLDivElement>(null)
  useWheelGestures(boxRef, { isEnabled: false, onPan, onZoom })
  return <div ref={boxRef} id="disabled" />
}

function wheel(id: string, init: WheelEventInit, wheelDeltaY = 0): WheelEvent {
  const event = new WheelEvent("wheel", { bubbles: true, cancelable: true, ...init })
  Object.defineProperty(event, "wheelDeltaY", { value: wheelDeltaY })
  document.getElementById(id)!.dispatchEvent(event)
  return event
}

beforeEach(() => {
  onPan.mockClear()
  onZoom.mockClear()
  render(<Surface />)
})

it("pans with a trackpad's two fingers", () => {
  wheel("own", { deltaX: 3, deltaY: 7 }, -21)
  expect(onPan).toHaveBeenCalledWith({ x: 3, y: 7 })
  expect(onZoom).not.toHaveBeenCalled()
})

it("zooms in with a mouse wheel's notch, at the pointer", () => {
  wheel("own", { deltaY: -120, clientX: 30, clientY: 40 }, 120)
  expect(onZoom).toHaveBeenCalledWith(expect.closeTo(Math.exp(0.12)), { x: 30, y: 40 })
  expect(onPan).not.toHaveBeenCalled()
})

describe("in the desktop app", () => {
  const invoke = vi.fn(async (_command: string) => undefined)

  beforeAll(() => {
    vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {} })
    vi.stubGlobal("__GIGACHAD_DESKTOP__", { mode: "prod", serverOrigin: null })
    createDesktopPlatform(window, { invoke })
  })

  beforeEach(() => {
    invoke.mockClear()
    render(
      <>
        <DisabledSurface />
        <div id="beside" />
        <div id="terminal" />
      </>,
    )
    // As xterm does with every wheel it gets
    document.getElementById("terminal")!.addEventListener("wheel", (event) => {
      event.preventDefault()
      event.stopPropagation()
    })
  })

  it("zooms only the surface with ctrl+wheel over it", () => {
    wheel("own", { deltaY: -5, ctrlKey: true })
    expect(onZoom).toHaveBeenCalled()
    expect(invoke).not.toHaveBeenCalled()
  })

  it.each(["beside", "disabled", "terminal"])("zooms the app with ctrl+wheel over %s", (id) => {
    wheel(id, { deltaY: -5, ctrlKey: true })
    expect(invoke).toHaveBeenCalledWith("plugin:webview|set_webview_zoom", expect.anything())
  })
})

it("zooms with a pinch, which browsers report with ctrl", () => {
  wheel("own", { deltaY: 5, ctrlKey: true })
  expect(onZoom).toHaveBeenCalledWith(expect.closeTo(Math.exp(-0.05)), expect.anything())
})

it("leaves a wheel over something nested to it", () => {
  expect(wheel("nested", { deltaY: 5 }).defaultPrevented).toBe(false)
  expect(onPan).not.toHaveBeenCalled()
})
