// Tests of a thread's context usage: the bar's shares, the breakdown popover, and the top bar's usage readout without one.
import { afterEach, describe, expect, it } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { formatCount } from "@/lib/utils"
import { contextBar, formatShare, type ContextBreakdown } from "../contextUsage"
import { PiUsage, type PiUsageStats } from "../PiTopBar"
import type { FactoryAgentRow } from "@/lib/domain/factory"

const count = (tokens: number, estimated = false) => ({ tokens, estimated })

/** The lean breakdown every harness with `contextUsage` sends: no per-tool rows, skills, conversation split or reserve. */
const LEAN: ContextBreakdown = {
  usedTokens: 400,
  windowTokens: 1_000,
  systemPrompt: count(40),
  contextFiles: [],
  builtinTools: count(60),
  mcpServers: [],
  conversation: count(300),
}

/** A breakdown with every optional detail, as the Pi harness sends it. */
const RICH: ContextBreakdown = {
  ...LEAN,
  systemPrompt: count(40),
  skills: [{ name: "pdf", ...count(12, true) }, { name: "tmux", ...count(8, true) }],
  contextFiles: [{ path: "/w/repo/AGENTS.md", ...count(10) }],
  builtinTools: { ...count(30), tools: [{ name: "read", ...count(20) }, { name: "bash", ...count(10) }] },
  mcpServers: [
    { name: "browser", ...count(5), tools: [{ name: "open", ...count(5) }] },
    { name: "gigachad", ...count(25), tools: [{ name: "factory", ...count(15) }, { name: "memory_store", ...count(10) }] },
  ],
  conversationParts: {
    user: count(50), assistant: count(100), thinking: count(0), toolCalls: count(40), toolResults: count(110, true), other: count(0),
  },
  compactionReserveTokens: 100,
}

const stats: PiUsageStats = { contextUsage: { tokens: 400, contextWindow: 1_000, percent: 40 } }

function openBreakdown(breakdown: ContextBreakdown): HTMLElement {
  render(<PiUsage stats={stats} context={breakdown} />)
  fireEvent.click(screen.getByRole("button", { name: /Context breakdown/ }))
  return screen.getByRole("dialog", { name: "Context breakdown" })
}

const unfold = (panel: HTMLElement, label: string) => fireEvent.click(within(panel).getByRole("button", { name: new RegExp(`^${label}:`) }))

describe("ContextUsagePopover", () => {
  it("names the harness's own session id once the harness has one", () => {
    render(<PiUsage stats={stats} context={LEAN} harnessSessionId="pi-session-1" />)
    fireEvent.click(screen.getByRole("button", { name: /Context breakdown/ }))
    expect(within(screen.getByRole("dialog", { name: "Context breakdown" })).getByText("pi-session-1")).toBeInTheDocument()
  })
})

describe("contextBar", () => {
  it("fills the used share by part tokens, then free space and the compaction buffer", () => {
    const bar = contextBar({ ...LEAN, compactionReserveTokens: 100 })
    const share = Object.fromEntries(bar.segments.map((segment) => [segment.id, segment.share]))
    expect(share).toEqual({ system: expect.closeTo(0.04), tools: expect.closeTo(0.06), conversation: expect.closeTo(0.3), free: expect.closeTo(0.5), buffer: expect.closeTo(0.1) })
    expect(bar.measured).toBe(true)
    expect(bar.compactAt).toBeCloseTo(0.9)
  })

  it("has no buffer or compaction mark without a reserve, and splits the parts alone without a window", () => {
    expect(contextBar(LEAN).compactAt).toBeNull()
    expect(contextBar(LEAN).segments.map((segment) => segment.id)).toEqual(["system", "tools", "conversation", "free"])
    const unmeasured = contextBar({ ...LEAN, windowTokens: null })
    expect(unmeasured.measured).toBe(false)
    expect(unmeasured.segments.reduce((sum, segment) => sum + segment.share, 0)).toBeCloseTo(1)
  })

  it("formats counts and shares", () => {
    expect([950, 11_500, 1_048_576].map(formatCount)).toEqual(["950", "11.5k", "1.05M"])
    expect([999_499_999, 999_500_000, 1_234_000_000].map(formatCount)).toEqual(["999M", "1B", "1.23B"])
    expect([formatShare(1, 1_000), formatShare(37, 100), formatShare(0, 10)]).toEqual(["<1%", "37%", "0%"])
  })
})

describe("PiUsage with a breakdown", () => {
  afterEach(cleanup)

  it("lists the system prompt with its skills, context files and the conversation split", () => {
    const panel = openBreakdown(RICH)
    expect(within(panel).getByText("40.0%")).toBeTruthy()
    expect(within(panel).getByText("400 of 1k tokens")).toBeTruthy()

    unfold(panel, "System prompt")
    expect(within(panel).getByText("pdf")).toBeTruthy()
    expect(within(panel).getByText("~12")).toBeTruthy()
    unfold(panel, "Context files")
    expect(within(panel).getByText("/w/repo/AGENTS.md")).toBeTruthy()

    const conversationRows = ["User", "Assistant", "Tool calls", "Tool results"]
    for (const label of conversationRows) expect(within(panel).getByText(label)).toBeTruthy()
    // Empty parts are left out, the estimated one is marked
    expect(within(panel).queryByText("Thinking")).toBeNull()
    expect(within(panel).queryByText("Other")).toBeNull()
    expect(within(panel).getByText("~110")).toBeTruthy()
    expect(within(panel).getByText("Compaction buffer")).toBeTruthy()
  })

  it("unfolds the built-in tools and each MCP server as separate groups with their tool rows", () => {
    const panel = openBreakdown(RICH)
    unfold(panel, "Tools")
    const groups = within(panel).getAllByText(/^(Built-in|MCP · .+)$/).map((label) => label.textContent)
    expect(groups).toEqual(["Built-in", "MCP · gigachad", "MCP · browser"])
    for (const tool of ["read", "bash", "factory", "memory_store", "open"]) expect(within(panel).getByText(tool)).toBeTruthy()
  })

  it("names tools nobody has measured yet without a number", () => {
    const panel = openBreakdown({
      ...RICH,
      builtinTools: { ...count(3, true), tools: [{ name: "write", ...count(2, true) }] },
      mcpServers: [{ name: "gigachad", ...count(39, true) }],
    })
    unfold(panel, "Tools")
    expect(within(panel).getByRole("button", { name: /^Tools: not measured/ }).textContent).toBe("Toolsnot measured")
    expect(within(panel).getByText("write").closest("li")!.textContent).toBe("write")
    expect(within(panel).queryByText(/~39/)).toBeNull()
  })

  it("omits the detail a lean breakdown lacks", () => {
    const panel = openBreakdown(LEAN)
    expect(within(panel).queryByRole("button", { name: /^(System prompt|Tools):/ })).toBeNull()
    expect(within(panel).queryByText("Context files")).toBeNull()
    expect(within(panel).getByText("Conversation", { selector: "span.truncate" })).toBeTruthy()
    expect(within(panel).queryByText("User")).toBeNull()
    expect(within(panel).getByText("Free space")).toBeTruthy()
    expect(within(panel).queryByText("Compaction buffer")).toBeNull()
  })

  it("shows no window, percentage or free space when the window is unknown", () => {
    const panel = openBreakdown({ ...RICH, windowTokens: null })
    expect(within(panel).getByText("tokens, window unknown")).toBeTruthy()
    expect(within(panel).queryByText(/%$/, { selector: "header span" })).toBeNull()
    expect(within(panel).queryByText("window")).toBeNull()
    expect(within(panel).queryByText("Free space")).toBeNull()
    expect(within(panel).queryByText("Compaction buffer")).toBeNull()
  })

  it("lists built-in tools flat without an MCP server", () => {
    const panel = openBreakdown({ ...RICH, mcpServers: [] })
    unfold(panel, "Tools")
    expect(within(panel).getByText("read")).toBeTruthy()
    expect(within(panel).queryByText("Built-in")).toBeNull()
  })

  it("stays a plain readout without a breakdown", () => {
    const { container } = render(<PiUsage stats={stats} />)
    expect(screen.queryByRole("button")).toBeNull()
    expect(container.textContent).toContain("400 (40%)")
  })
})

describe("the top bar usage element rendered from PiUsageStats", () => {
  afterEach(cleanup)

  const withContext: PiUsageStats = { contextUsage: { tokens: 450000, percent: 45, contextWindow: 1000000 } }
  const activeAgents = [{ id: "coder:a" }, { id: "coder:b" }] as unknown as readonly FactoryAgentRow[]

  it("shows the context readout in its warning tone and the active subsessions, without cost or cached share", () => {
    const { container } = render(<PiUsage stats={withContext} activeAgents={activeAgents} />)
    expect(container.textContent).toContain("2")
    expect(container.textContent).toContain("450k (45%)")
    expect(container.querySelector(".text-warning")).not.toBeNull()
    expect(container.textContent).not.toContain("$")
    expect(container.textContent).not.toContain("cached")
  })

  it("shows the active count as plain text, with no popover trigger, without an agent window host", () => {
    const { container } = render(<PiUsage stats={withContext} activeAgents={activeAgents} />)
    expect(container.textContent).toContain("2")
    expect(container.querySelector("button")).toBeNull()
  })
})
