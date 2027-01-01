// Which strokes a lasso selects.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { strokesInLasso } from "@/features/editor/canvas/selection/canvasSelection"
import type { StrokeData } from "@/lib/drawing"

describe("strokesInLasso", () => {
  const stroke = (id: string, x: number): StrokeData => ({ id, points: [[x, 5], [x + 1, 5]], color: "#000", width: 2 })
  const loop: [number, number][] = [[0, 0], [20, 0], [20, 10], [0, 10]]

  it("selects strokes by id, mostly-covered strokes only", () => {
    expect([...strokesInLasso([stroke("in", 5), stroke("out", 50), stroke("half", 19.5)], loop)]).toEqual(["in"])
  })

  it("measures a straight line by its length, not by its two end points", () => {
    const line = (id: string, end: number): StrokeData => ({ id, points: [[0, 5], [end, 5]], color: "#000", width: 2 })
    expect([...strokesInLasso([line("mostly inside", 25), line("mostly outside", 60)], loop)]).toEqual(["mostly inside"])
  })

  const drawn = (id: string, ...points: number[][]): StrokeData => ({ id, points, color: "#000", width: 2 })

  it.each([
    ["crosses the lasso's edge with most of its length inside", drawn("s", [5, 5], [24, 5]), true],
    ["runs along the edge of the lasso's bounds", drawn("s", [0, 2], [0, 8]), true],
    ["only touches the lasso's bounds from outside", drawn("s", [20, 5], [30, 5]), false],
    ["is a single point inside", drawn("s", [5, 5]), true],
    ["is a single point outside", drawn("s", [50, 5]), false],
  ])("judges a stroke that %s", (_, candidate, isSelected) => {
    expect(strokesInLasso([candidate], loop).has("s")).toBe(isSelected)
  })

  it("leaves a stroke inside the bounds but outside a concave lasso", () => {
    const notched: [number, number][] = [[0, 0], [30, 0], [30, 30], [20, 30], [20, 10], [10, 10], [10, 30], [0, 30]]
    expect([...strokesInLasso([drawn("in notch", [12, 20], [18, 20])], notched)]).toEqual([])
  })
})
