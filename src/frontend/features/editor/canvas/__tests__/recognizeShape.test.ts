import { describe, expect, it } from "vitest"
import { recognizeShape } from "@/features/editor/canvas/ink/recognizeShape"

const loop = (point: (angle: number) => number[], turn = 1) => Array.from({ length: 41 }, (_, index) => point((index / 40) * 2 * Math.PI * turn))
const round = (radius: number, turn?: number) => loop((angle) => [radius * Math.cos(angle), radius * Math.sin(angle)], turn)

describe("recognizeShape", () => {
  it.each([
    ["box", [[0, 0], [100, 3], [102, 60], [1, 58], [3, 4]]],
    ["ellipse", round(50)],
    ["diamond", [[50, 0], [100, 40], [52, 80], [0, 41], [47, 3]]],
  ])("tells a wobbly %s", (kind, points) => {
    expect(recognizeShape(points as number[][])?.kind).toBe(kind)
  })

  it.each([
    ["a small loop, such as an o", round(8)],
    ["an open arc", round(50, 0.6)],
    ["a line", [[0, 0], [200, 2]]],
  ])("leaves %s as ink", (_name, points) => {
    expect(recognizeShape(points)).toBeNull()
  })
})
