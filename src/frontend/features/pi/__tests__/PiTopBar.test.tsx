import { afterEach, describe, expect, it, vi } from "vitest"
import { useState, type ReactNode } from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { ModelsResponse } from "@/lib/domain/types"
import { PiTopBar, PiTopBarPlaceContext, piModelFor, usePiTopBarPlace, usePlaceInPiTopBar, type PiCatalogProps, type PiSessionControls, type PiTopBarHeader, type PiTopBarSlots } from "../PiTopBar"
import type { PiModel } from "../types"

vi.mock("@/lib/client/api", () => ({
  fetchPiCatalog: vi.fn(() => new Promise(() => {})),
  fetchHarnessUsage: vi.fn(() => new Promise(() => {})),
  fetchThreadUsage: vi.fn(() => new Promise(() => {})),
  updateUserSettings: vi.fn(async () => ({})),
}))

const MODELS: ModelsResponse = {
  ollama: [],
  providers: [
    { label: "Pi", provider_id: "litellm_proxy", models: ["anthropic/claude-haiku-4-5", "anthropic/claude-opus-4-5"], source: "pi" },
    { label: "OpenRouter", provider_id: "openrouter", models: ["acme/model-x", "acme/gone"] },
  ],
  defaults: { small_model: "", vision_model: "" },
  tab_order: ["Pi", "OpenRouter"],
  unavailable: ["openrouter/acme/gone"],
}
const MODEL_PROPS: PiCatalogProps = { models: MODELS, onProvidersChange: async () => {}, onDefaultsChange: async () => {}, placement: "below" }

const HAIKU: PiModel = { provider: "anthropic", id: "claude-haiku-4-5", name: "Claude Haiku 4.5", reasoning: true }
const OPUS: PiModel = { provider: "anthropic", id: "claude-opus-4-5", name: "Claude Opus 4.5", reasoning: true }
const GPT: PiModel = { provider: "openai", id: "gpt-5", reasoning: true }

function controls(overrides: Partial<PiSessionControls> = {}): PiSessionControls {
  return {
    model: OPUS,
    models: [HAIKU, OPUS, GPT],
    thinkingLevel: "medium",
    thinkingLevels: ["off", "minimal", "low", "medium", "high"],
    stats: null,
    onModel: vi.fn(),
    onThinking: vi.fn(),
    ...overrides,
  }
}

function header(overrides: Partial<PiTopBarHeader> = {}): PiTopBarHeader {
  return { tone: "ready", sessionName: undefined, controls: controls(), column: null, ...overrides }
}

/** The tab top bar's places, in the chat's order: thinking, model, usage. */
function topBarSlots(): PiTopBarSlots & { bar: HTMLElement } {
  const bar = document.createElement("div")
  const [thinking, model, usage] = [0, 1, 2].map(() => bar.appendChild(document.createElement("div")))
  document.body.append(bar)
  return { bar, thinking, model, usage, brainstorm: null }
}

describe("PiTopBar", () => {
  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    document.body.innerHTML = ""
  })

  it("switches the harness in the model dropdown's Manage models, not in a pill of its own", () => {
    const slots = topBarSlots()
    const choice = { harness: "pi-bare", harnesses: [{ id: "pi-bare", label: "Pi" }, { id: "codex-bare", label: "Codex" }], onHarness: vi.fn() }
    render(<PiTopBar slots={slots} header={header({ harnessChoice: choice })} modelProps={MODEL_PROPS} />)
    expect(slots.thinking).toContainElement(screen.getByRole("button", { name: "Reasoning: medium" }))
    expect(screen.queryByRole("button", { name: /^Harness/ })).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: /^Model: / }))
    expect(screen.queryByRole("radio", { name: "Pi" })).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Manage models" }))
    expect(screen.getByRole("radio", { name: "Pi" })).toHaveAttribute("aria-checked", "true")
    fireEvent.click(screen.getByRole("radio", { name: "Codex" }))
    expect(choice.onHarness).toHaveBeenCalledWith("codex-bare")
  })

  it("shows the session's model by its catalog entry and offers only the catalog models Pi offers and the gateway serves", () => {
    const offered = [OPUS, GPT, { provider: "openrouter", id: "acme/model-x" }, { provider: "openrouter", id: "acme/gone" }]
    const props = controls({ models: offered })
    render(<PiTopBar slots={topBarSlots()} header={header({ controls: props })} modelProps={MODEL_PROPS} />)
    fireEvent.click(screen.getByRole("button", { name: "Model: anthropic/claude-opus-4-5" }))
    expect(screen.getByRole("menuitemradio", { name: "claude-opus-4-5" })).toHaveAttribute("aria-checked", "true")
    expect(screen.queryByRole("menuitemradio", { name: "claude-haiku-4-5" })).toBeNull()
    expect(screen.queryByRole("menuitemradio", { name: "gpt-5" })).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "OpenRouter" }))
    expect(screen.queryByRole("menuitemradio", { name: "acme/gone" })).toBeNull()
    fireEvent.click(screen.getByRole("menuitemradio", { name: "acme/model-x" }))
    expect(props.onModel).toHaveBeenCalledWith({ provider: "openrouter", id: "acme/model-x" })
  })

  it("offers a proprietary harness every model it has, as one tab named after it", () => {
    // Claude Code names its models bare (`claude-opus-5-5`), so `piGatewayId` makes `claudeAgent/claude-opus-5-5`, which the catalog has no entry for
    const opus55: PiModel = { provider: "claudeAgent", id: "claude-opus-5-5", reasoning: true }
    const sonnet55: PiModel = { provider: "claudeAgent", id: "claude-sonnet-5-5", reasoning: true }
    const props = controls({ model: opus55, models: [opus55, sonnet55] })
    const choice = { harness: "claudeAgent", harnesses: [{ id: "claudeAgent", label: "Claude" }], onHarness: vi.fn() }
    render(<PiTopBar slots={topBarSlots()} header={header({ controls: props, harnessChoice: choice })} modelProps={MODEL_PROPS} />)
    fireEvent.click(screen.getByRole("button", { name: "Model: claude-opus-5-5" }))
    expect(screen.queryByText("No models added yet")).toBeNull()
    // The catalog's own providers (Pi, OpenRouter) are not this harness's: it lists its models only, under its own name
    expect(screen.queryByRole("button", { name: "Pi" })).toBeNull()
    expect(screen.queryByRole("button", { name: "OpenRouter" })).toBeNull()
    expect(screen.queryByRole("menuitemradio", { name: "acme/model-x" })).toBeNull()
    expect(screen.getByRole("menuitemradio", { name: "claude-opus-5-5" })).toHaveAttribute("aria-checked", "true")
    fireEvent.click(screen.getByRole("menuitemradio", { name: "claude-sonnet-5-5" }))
    expect(props.onModel).toHaveBeenCalledWith(sonnet55)
  })

  it("lets Manage models keep a proprietary harness's models, and offers only those", () => {
    const stored = new Map<string, string>()
    vi.stubGlobal("localStorage", { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => { stored.set(key, value) } })
    const opus55: PiModel = { provider: "claudeAgent", id: "claude-opus-5-5", reasoning: true }
    const sonnet55: PiModel = { provider: "claudeAgent", id: "claude-sonnet-5-5", reasoning: true }
    const props = controls({ model: opus55, models: [opus55, sonnet55] })
    const choice = { harness: "claudeAgent", harnesses: [{ id: "claudeAgent", label: "Claude" }], onHarness: vi.fn() }
    render(<PiTopBar slots={topBarSlots()} header={header({ controls: props, harnessChoice: choice })} modelProps={MODEL_PROPS} />)
    fireEvent.click(screen.getByRole("button", { name: "Model: claude-opus-5-5" }))
    fireEvent.click(screen.getByRole("button", { name: "Manage models" }))
    // Every model of the harness, none of the catalog's providers
    expect(screen.getByText("2 of 2 added")).toBeInTheDocument()
    expect(screen.queryByText("From Pi")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "claude-sonnet-5-5" }))
    expect(screen.getByText("1 of 2 added")).toBeInTheDocument()
    expect(JSON.parse(localStorage.getItem("user-settings") ?? "{}").harness_models).toEqual({ claudeAgent: ["claude-opus-5-5"] })
    fireEvent.click(screen.getByRole("button", { name: "Back to model selector" }))
    expect(screen.getByRole("menuitemradio", { name: "claude-opus-5-5" })).toBeInTheDocument()
    expect(screen.queryByRole("menuitemradio", { name: "claude-sonnet-5-5" })).toBeNull()
  })
})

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

describe("the bar's place", () => {
  afterEach(cleanup)

  /** A bar holding the place, with a thread that hands it `content` while mounted. */
  function BarWithThread({ content, isMounted = true }: { content: ReactNode; isMounted?: boolean }) {
    const [placed, place] = usePiTopBarPlace()
    return (
      <PiTopBarPlaceContext.Provider value={place}>
        <div data-testid="bar">{placed}</div>
        {isMounted && <Thread content={content} />}
      </PiTopBarPlaceContext.Provider>
    )
  }
  function Thread({ content }: { content: ReactNode }) {
    usePlaceInPiTopBar(content)
    return null
  }

  it("shows what a thread places, replaces it and clears it when the thread unmounts", () => {
    const first = <span>first controls</span>
    const second = <span>second controls</span>
    const { rerender } = render(<BarWithThread content={first} />)
    expect(screen.getByTestId("bar")).toHaveTextContent("first controls")

    rerender(<BarWithThread content={second} />)
    expect(screen.getByTestId("bar")).toHaveTextContent("second controls")

    rerender(<BarWithThread content={second} isMounted={false} />)
    expect(screen.getByTestId("bar")).toBeEmptyDOMElement()
  })

  it("keeps another thread's controls when a thread that was replaced unmounts", () => {
    const first = <span>first controls</span>
    const second = <span>second controls</span>
    function TwoThreads() {
      const [placed, place] = usePiTopBarPlace()
      const [hasFirst, setHasFirst] = useState(true)
      return (
        <PiTopBarPlaceContext.Provider value={place}>
          <div data-testid="bar">{placed}</div>
          {hasFirst && <Thread content={first} />}
          <Thread content={second} />
          <button onClick={() => setHasFirst(false)}>drop first</button>
        </PiTopBarPlaceContext.Provider>
      )
    }
    render(<TwoThreads />)
    fireEvent.click(screen.getByRole("button", { name: "drop first" }))
    expect(screen.getByTestId("bar")).toHaveTextContent("second controls")
  })
})
