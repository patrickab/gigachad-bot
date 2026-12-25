// Which wheel pans, which zooms and which is left alone.
import { useRef } from "react"
import { render } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { useWheelGestures } from "@/hooks/useWheelGestures"

const onPan = vi.fn()
const onZoom = vi.fn()
const isNested = (target: Element) => target.id === "nested"

function Surface() {
  const boxRef = useRef<HTMLDivElement>(null)
  useWheelGestures(boxRef, { ignoreTarget: isNested, onPan, onZoom })
  return <div ref={boxRef}><div id="own" /><div id="nested" /></div>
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

it("zooms with a pinch, which browsers report with ctrl", () => {
  wheel("own", { deltaY: 5, ctrlKey: true })
  expect(onZoom).toHaveBeenCalledWith(expect.closeTo(Math.exp(-0.05)), expect.anything())
})

it("leaves a wheel over something nested to it", () => {
  expect(wheel("nested", { deltaY: 5 }).defaultPrevented).toBe(false)
  expect(onPan).not.toHaveBeenCalled()
})
