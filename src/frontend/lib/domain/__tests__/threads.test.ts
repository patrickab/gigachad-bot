// The harness catalog's pure model rules of `lib/domain/threads.ts`: selectable harnesses, a stored Claude choice on Pi, first named model.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { choiceOnServedHarness, firstNamedModel, selectableHarnesses, sessionSkillText } from "../threads"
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

describe("choiceOnServedHarness", () => {
  const pi: Harness = {
    ...harness("pi-bare", []),
    models: [model("default"), { ...model("anthropic/claude-opus-5-5"), thinkingLevels: ["low", "medium", "high"] }, model("anthropic/claude-haiku-5")],
  }
  const harnesses = [pi, harness("claude-bare", [])]

  it.each([
    ["keeps a thinking level the Pi model offers", "claude-opus-5-5", "high", { harness: "pi-bare", model: "anthropic/claude-opus-5-5", thinking: "high" }],
    ["drops a thinking level the Pi model does not offer", "claude-opus-5-5", "xhigh", { harness: "pi-bare", model: "anthropic/claude-opus-5-5", thinking: null }],
    ["drops thinking for a Pi model without reasoning", "claude-haiku-5", "medium", { harness: "pi-bare", model: "anthropic/claude-haiku-5", thinking: null }],
    ["maps a slug Pi does not list to nothing", "claude-sonnet-1", "high", null],
  ])("maps a Claude harness choice to Pi's anthropic model: %s", (_case, slug, thinking, expected) => {
    expect(choiceOnServedHarness({ harness: "claude-bare", model: slug, thinking }, harnesses)).toEqual(expected)
  })

  it("returns a Pi choice unchanged", () => {
    const choice = { harness: "pi-bare", model: "zai/glm-5-3", thinking: "low" }
    expect(choiceOnServedHarness(choice, harnesses)).toBe(choice)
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

describe("sessionSkillText", () => {
  it("names a skill of the session as its harness does, and leaves every other text", () => {
    const commands = [{ name: "skill:deploy" }]
    expect(sessionSkillText("$deploy now", commands)).toBe("/skill:deploy now")
    expect(sessionSkillText("$repomix now", commands)).toBe("$repomix now")
    expect(sessionSkillText("$3d-print now", [{ name: "skill:3d-print" }])).toBe("/skill:3d-print now")
    expect(sessionSkillText("$foo.bar", [{ name: "skill:foo.bar" }])).toBe("/skill:foo.bar")
    expect(sessionSkillText("$100 now", [{ name: "skill:100" }])).toBe("$100 now")
    expect(sessionSkillText("costs $deploy", commands)).toBe("costs $deploy")
  })
})
