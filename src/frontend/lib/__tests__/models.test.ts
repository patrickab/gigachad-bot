// A model's id for the gateway and for the model picker, and the picker's model groups.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import type { ModelsResponse } from "@/lib/domain/types"
import { gatewayModelId, modelGroups, PI_LITELLM_ID, selectorIdOf, servedModel } from "@/lib/models"

describe("gatewayModelId", () => {
  it("drops the proxy hop of a Pi selector", () => {
    expect(gatewayModelId(`${PI_LITELLM_ID}/anthropic/claude-opus-5`)).toBe("anthropic/claude-opus-5")
  })

  it("renames gemini to the gateway's google", () => {
    expect(gatewayModelId("gemini/gemini-3.5-flash")).toBe("google/gemini-3.5-flash")
  })

  it("passes every other provider through, and a name without a provider", () => {
    expect(gatewayModelId("ollama/gemma4:31b-cloud")).toBe("ollama/gemma4:31b-cloud")
    expect(gatewayModelId("openrouter/vendor/model")).toBe("openrouter/vendor/model")
    expect(gatewayModelId("constructor/model")).toBe("constructor/model")
    expect(gatewayModelId("claude-opus-5")).toBe("claude-opus-5")
  })
})

describe("modelGroups", () => {
  const catalog: ModelsResponse = {
    ollama: ["ollama/gemma4"],
    providers: [
      { label: "OpenRouter", provider_id: "openrouter", models: ["zeta", "gone", "alpha"] },
      { label: "Empty", provider_id: "empty", models: ["gone"] },
      { label: "Pi", provider_id: PI_LITELLM_ID, models: ["mistral/large", "anthropic/claude-sonnet-5"], source: "pi" },
    ],
    defaults: { small_model: "", vision_model: "" },
    tab_order: ["Mistral", "OpenRouter"],
    unavailable: ["openrouter/gone", "empty/gone"],
  }

  it("groups the served models, Pi's by provider, in the saved order with unlisted providers last and no empty group", () => {
    expect(modelGroups(catalog)).toEqual([
      { label: "Mistral", models: [`${PI_LITELLM_ID}/mistral/large`] },
      { label: "OpenRouter", models: ["openrouter/alpha", "openrouter/zeta"] },
      { label: "Anthropic", models: [`${PI_LITELLM_ID}/anthropic/claude-sonnet-5`] },
      { label: "Ollama", models: ["ollama/gemma4"] },
    ])
  })
})

describe("selectorIdOf", () => {
  const models: ModelsResponse = {
    ollama: ["ollama/gemma4"],
    providers: [
      { label: "Gemini", provider_id: "gemini", models: ["gemini-3.5-flash"] },
      { label: "Pi", provider_id: PI_LITELLM_ID, models: ["anthropic/claude-sonnet-5"], source: "pi" },
    ],
    defaults: { small_model: "", vision_model: "" },
    tab_order: [],
    unavailable: [],
  }

  it("names a gateway model by the catalog's selector id, else by its own id", () => {
    expect(selectorIdOf(models, "google/gemini-3.5-flash")).toBe("gemini/gemini-3.5-flash")
    expect(selectorIdOf(models, "anthropic/claude-sonnet-5")).toBe(`${PI_LITELLM_ID}/anthropic/claude-sonnet-5`)
    expect(selectorIdOf(models, "ollama/gemma4")).toBe("ollama/gemma4")
    expect(selectorIdOf(models, "openai/gone")).toBe("openai/gone")
  })
})

describe("servedModel", () => {
  const opus = `${PI_LITELLM_ID}/anthropic/claude-opus-5`
  const catalog: ModelsResponse = {
    ollama: [], unavailable: ["openai/gpt"], tab_order: [], defaults: { small_model: opus, vision_model: opus },
    providers: [
      { label: "Pi", provider_id: PI_LITELLM_ID, source: "pi", models: ["anthropic/claude-opus-5"] },
      { label: "OpenAI", provider_id: "openai", models: ["gpt"] },
    ],
  }

  it("keeps a remembered model that is served, in either form of its id, and any while the catalog loads", () => {
    expect(servedModel(catalog, opus)).toBe(opus)
    expect(servedModel(catalog, "anthropic/claude-opus-5")).toBe("anthropic/claude-opus-5")
    expect(servedModel(undefined, "m")).toBe("m")
  })

  it("drops one that is gone or unavailable", () => {
    expect(servedModel(catalog, "m")).toBeNull()
    expect(servedModel(catalog, "openai/gpt")).toBeNull()
  })
})
