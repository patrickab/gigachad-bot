import { describe, expect, it } from "vitest"
import { firstNamedModel, selectableHarnesses } from "../threads"
import type { Harness } from "../threads"

const model = (id: string) => ({ id, label: id, contextWindow: null, thinkingLevels: [] })
const harness = (id: string, models: string[]): Harness => ({ id, label: id, capabilities: [], available: true, models: models.map(model) })

describe("selectableHarnesses", () => {
  it("offers only bare harnesses that are available and list models", () => {
    const harnesses = [
      harness("claudeAgent", ["claude-opus-5-5"]),
      harness("claude-bare", ["claude-opus-5-5"]),
      harness("codex-bare", []),
      { ...harness("pi-bare", ["default"]), available: false },
    ]
    expect(selectableHarnesses(harnesses).map(({ id }) => id)).toEqual(["claude-bare"])
  })
})

describe("firstNamedModel", () => {
  it("skips the harness's inherited default model", () => {
    expect(firstNamedModel(harness("pi-bare", ["default", "zai/glm-5-3"]))?.id).toBe("zai/glm-5-3")
  })

  it("answers the inherited default when it is the only model", () => {
    expect(firstNamedModel(harness("pi-bare", ["default"]))?.id).toBe("default")
  })
})
