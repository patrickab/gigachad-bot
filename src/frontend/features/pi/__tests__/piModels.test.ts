// Which of Pi's own models a thread's model names.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { piModelFor } from "../piModels"
import type { PiModel } from "../types"

describe("piModelFor", () => {
  const models: PiModel[] = [
    { provider: "anthropic", id: "claude-opus-5" },
    { provider: "gateway", id: "anthropic/claude-opus-5" },
    { provider: "gateway", id: "openrouter/acme/model-x" },
    { provider: "gateway", id: "google/gemini-3.5-flash" },
  ]
  it("prefers the session's own provider, else Pi's gateway provider", () => {
    expect(piModelFor(models, "litellm_proxy/anthropic/claude-opus-5")).toEqual({ provider: "anthropic", id: "claude-opus-5" })
    expect(piModelFor(models, "openrouter/acme/model-x")).toEqual({ provider: "gateway", id: "openrouter/acme/model-x" })
    expect(piModelFor(models, "gemini/gemini-3.5-flash")).toEqual({ provider: "gateway", id: "google/gemini-3.5-flash" })
    expect(piModelFor(models, "openrouter/acme/gone")).toBeNull()
  })
})
