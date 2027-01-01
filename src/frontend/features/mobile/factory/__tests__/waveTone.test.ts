// @vitest-environment node
import { describe, expect, it } from "vitest"
import type { FactoryWaveRow } from "@/lib/domain/factory"
import { waveTone } from "@/features/factory/states"

const tone = (fields: Partial<FactoryWaveRow>) =>
  waveTone({ stage: "building", running: true, attention: false, interrupted: false, ...fields } as FactoryWaveRow)

describe("waveTone", () => {
  it.each(["reviewing", "merging"] as const)("shows a %s wave as landing only while its runner lives", (stage) => {
    expect(tone({ stage })).toBe("landing")
    expect(tone({ stage, running: false })).toBe("idle")
  })

  it("puts what needs you before the stage", () => {
    expect(tone({})).toBe("active")
    expect(tone({ stage: "merged", running: false })).toBe("done")
    expect(tone({ stage: "reviewing", attention: true })).toBe("attention")
    expect(tone({ stage: "reviewing", attention: true, interrupted: true })).toBe("attention")
  })
})
