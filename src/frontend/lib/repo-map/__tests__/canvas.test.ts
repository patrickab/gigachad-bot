// Tests where the repo map's drawing lies after a wheel or a touch pinch: moved with two fingers, zoomed around the pointer.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { MapGraph } from "../types"
import { mountCanvas } from "../canvas"

const GRAPH: MapGraph = {
  repository: "repo", parseErrorFileCount: 0, viewsHash: "1", edges: [],
  nodes: [
    { id: "/", path: "", kind: "directory", state: "current", summary: null },
    { id: "a.ts", path: "a.ts", kind: "file", state: "current", summary: null, bytes: 1_000_000 },
  ],
}

const setTransform = vi.fn()
let unmount = () => {}
let surface: HTMLCanvasElement

/** Scale and offset the map was drawn with last, in screen px. */
function drawnCamera() {
  const worldTransforms = setTransform.mock.calls.filter(([scale]) => scale !== 1)
  const [scale, , , , x, y] = worldTransforms.at(-1) as number[]
  return { scale, x, y }
}

// jsdom has no PointerEvent
const touch = (type: string, pointerId: number, clientX: number, clientY: number) =>
  surface.dispatchEvent(Object.assign(new MouseEvent(type, { bubbles: true, clientX, clientY }), { pointerType: "touch", pointerId, isPrimary: pointerId === 1 }))

const wheel = (init: WheelEventInit) => surface.dispatchEvent(new WheelEvent("wheel", { bubbles: true, cancelable: true, ...init }))

beforeEach(() => {
  setTransform.mockClear()
  vi.stubGlobal("Path2D", class { moveTo() {} lineTo() {} arc() {} rect() {} closePath() {} })
  vi.stubGlobal("requestAnimationFrame", (draw: FrameRequestCallback) => { draw(performance.now()); return 0 })
  const context = new Proxy({ setTransform, measureText: () => ({ width: 10 }) } as Record<string, unknown>, { get: (target, name: string) => target[name] ?? (() => {}) })
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(context as never)
  const region = document.createElement("div")
  Object.defineProperties(region, { clientWidth: { value: 800 }, clientHeight: { value: 600 } })
  document.body.append(region)
  unmount = mountCanvas(region, { state: { graph: GRAPH, selectedId: null }, subscribe: () => () => {}, select: () => {} })
  surface = region.querySelector("canvas")!
  surface.setPointerCapture = () => {}
})

afterEach(() => {
  unmount()
  document.body.replaceChildren()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it("moves the map against the fingers, pixel for pixel", () => {
  const before = drawnCamera()
  wheel({ deltaX: 30, deltaY: 12 })
  const after = drawnCamera()
  expect(after.scale).toBe(before.scale)
  expect(after.x).toBeCloseTo(before.x! - 30)
  expect(after.y).toBeCloseTo(before.y! - 12)
})

it("keeps the point under the pointer in place while a pinch zooms", () => {
  const pointer = { x: 200, y: 150 }
  const worldAtPointer = ({ scale, x, y }: ReturnType<typeof drawnCamera>) => [(pointer.x - x!) / scale!, (pointer.y - y!) / scale!]
  const before = drawnCamera()
  wheel({ deltaY: -10, ctrlKey: true, clientX: pointer.x, clientY: pointer.y })
  const after = drawnCamera()
  expect(after.scale).toBeGreaterThan(before.scale!)
  expect(worldAtPointer(after)[0]).toBeCloseTo(worldAtPointer(before)[0]!)
  expect(worldAtPointer(after)[1]).toBeCloseTo(worldAtPointer(before)[1]!)
})

it("zooms and moves with two fingers on a touch screen, the second ending the first one's drag", () => {
  touch("pointerdown", 1, 300, 300)
  touch("pointermove", 1, 320, 300)
  const before = drawnCamera()
  touch("pointerdown", 2, 420, 300)
  touch("pointermove", 1, 290, 310)
  touch("pointermove", 2, 490, 310)
  const after = drawnCamera()
  // The fingers went from 100 to 200 px apart, their centre from (370, 300) to (390, 310)
  expect(after.scale).toBeCloseTo(before.scale! * 2)
  expect(after.x).toBeCloseTo(390 - (370 - before.x!) * 2)
  expect(after.y).toBeCloseTo(310 - (300 - before.y!) * 2)
})
