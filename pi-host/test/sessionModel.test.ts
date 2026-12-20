import { describe, expect, it } from "bun:test"
import { mkdtemp, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { lastSessionModel } from "../src/engine/index"

describe("lastSessionModel", () => {
  it("answers the last model and thinking level a Pi session file switched to", async () => {
    const path = join(await mkdtemp(join(tmpdir(), "session-model-")), "s.jsonl")
    await writeFile(path, [
      JSON.stringify({ type: "session", cwd: "/tmp" }),
      JSON.stringify({ type: "model_change", provider: "anthropic", modelId: "claude-opus-5-5" }),
      JSON.stringify({ type: "thinking_level_change", thinkingLevel: "low" }),
      "not json with _change",
      JSON.stringify({ type: "model_change", provider: "anthropic", modelId: "claude-haiku-4-5" }),
    ].join("\n"))
    expect(await lastSessionModel(path)).toEqual({ model: "anthropic/claude-haiku-4-5", thinking: "low" })
  })

  it("answers nothing for a session that never chose a model", async () => {
    const path = join(await mkdtemp(join(tmpdir(), "session-model-")), "s.jsonl")
    await writeFile(path, JSON.stringify({ type: "session", cwd: "/tmp" }))
    expect(await lastSessionModel(path)).toEqual({})
  })
})
