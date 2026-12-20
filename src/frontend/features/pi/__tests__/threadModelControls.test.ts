import { describe, expect, it } from "vitest"

import type { Harness } from "@/lib/client"

import { fixedHarness, threadModelControls } from "../ThreadView"

const piBare = {
  id: "pi-bare",
  label: "Pi",
  capabilities: [],
  models: [
    { id: "default", label: "Pi default", contextWindow: null, thinkingLevels: [] },
    { id: "anthropic/claude-haiku-4-5", label: "Claude Haiku 4.5", contextWindow: 200000, thinkingLevels: ["low"] },
  ],
} as unknown as Harness
const claude = {
  id: "claude-bare",
  label: "Claude",
  capabilities: [],
  models: [{ id: "claude-opus-5-5", label: "Claude Opus 5.5", contextWindow: 200000, thinkingLevels: [] }],
} as unknown as Harness

describe("threadModelControls", () => {
  it("does not list Pi's inherited default model, which names no model", () => {
    const { controls } = threadModelControls([piBare], { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: null }, () => {})
    expect(controls.models.map((model) => model.name)).toEqual(["Claude Haiku 4.5"])
  })

  it("keeps the default model shown while a thread still runs on it", () => {
    const { controls } = threadModelControls([piBare], { harness: "pi-bare", model: "default", thinking: null }, () => {})
    expect(controls.model?.name).toBe("Pi default")
  })

  it("switches to a harness's first named model, not its default", () => {
    const picked: unknown[] = []
    const { harnessChoice } = threadModelControls([claude, piBare], { harness: "claude-bare", model: "claude-opus-5-5", thinking: null }, (model) => picked.push(model))
    harnessChoice?.onHarness("pi-bare")
    expect(picked).toEqual([expect.objectContaining({ harness: "pi-bare", model: "anthropic/claude-haiku-4-5" })])
  })

  it("offers a started thread only its own harness, which the engine never lets it leave", () => {
    const { harnessChoice } = threadModelControls([claude, piBare], { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: null }, () => {})
    expect(fixedHarness(harnessChoice!).harnesses.map(({ id }) => id)).toEqual(["pi-bare"])
  })
})
