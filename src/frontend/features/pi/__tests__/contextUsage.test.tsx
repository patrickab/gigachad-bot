import { afterEach, describe, expect, it } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { contextBar, formatCount, formatShare, parseContextUsage, toolGroups, type ContextBreakdown, type ContextCategory } from "../contextUsage"
import { PiUsage, type PiSessionStats } from "../PiTopBar"

const category = (id: string, group: "prompt" | "conversation", chars: number, extra: object = {}) => ({ id, label: id, group, chars, images: 0, ...extra })

const BREAKDOWN = {
  model: "anthropic/claude-opus-5-5",
  contextWindow: 1_000,
  usedTokens: 400,
  compaction: { enabled: true, reserveTokens: 100 },
  totalChars: 1_000,
  categories: [
    category("system", "prompt", 100, { items: [{ name: "rules", chars: 60 }, { name: "docs", chars: 40 }] }),
    category("tools", "prompt", 300, { items: Array.from({ length: 10 }, (_, index) => ({ name: `tool${index}`, chars: 30 })) }),
    category("skills", "prompt", 0),
    category("toolResults", "conversation", 600, { images: 2 }),
  ],
}

/** The widget line the extension publishes. */
const line = (breakdown: object = BREAKDOWN, envelope: object = {}) => [JSON.stringify({ type: "context_usage", version: 1, breakdown, ...envelope })]

const parsed = () => parseContextUsage(line())!

describe("parseContextUsage", () => {
  it("reads the breakdown of a context_usage widget line", () => {
    expect(parsed()).toMatchObject({ model: "anthropic/claude-opus-5-5", usedTokens: 400, totalChars: 1_000, compaction: { enabled: true, reserveTokens: 100 } })
    expect(parsed().categories.map((entry) => entry.id)).toEqual(["system", "tools", "skills", "toolResults"])
  })

  it("is null without lines, for another version or a malformed line", () => {
    expect(parseContextUsage(undefined)).toBeNull()
    expect(parseContextUsage([])).toBeNull()
    expect(parseContextUsage(line(BREAKDOWN, { version: 2 }))).toBeNull()
    expect(parseContextUsage(["{not json"])).toBeNull()
  })

  it("drops unknown categories and sums the characters it keeps", () => {
    const breakdown = parseContextUsage(line({ ...BREAKDOWN, categories: [...BREAKDOWN.categories, category("bogus", "prompt", 5)] }))!
    expect(breakdown.categories).toHaveLength(4)
    expect(breakdown.totalChars).toBe(1_000)
  })
})

describe("category tokens", () => {
  it("takes the extension's per-model estimate", () => {
    const breakdown = parseContextUsage(line({ ...BREAKDOWN, categories: [category("system", "prompt", 100, { tokens: 37 })] }))!
    expect(breakdown.categories[0]!.tokens).toBe(37)
  })

  it("splits Pi's measurement by characters when the extension sent none", () => {
    expect(parsed().categories.map((entry) => entry.tokens)).toEqual([40, 120, 0, 240])
  })

  it("falls back to 4 chars per token before Pi measured", () => {
    expect(parseContextUsage(line({ ...BREAKDOWN, usedTokens: null }))!.categories[0]!.tokens).toBe(25)
  })
})

describe("contextBar", () => {
  it("fills the used share by characters, then free space and the buffer", () => {
    const bar = contextBar(parsed())
    const share = Object.fromEntries(bar.segments.map((segment) => [segment.id, segment.share]))
    expect(share).toEqual({ system: expect.closeTo(0.04), tools: expect.closeTo(0.12), toolResults: expect.closeTo(0.24), free: expect.closeTo(0.5), buffer: expect.closeTo(0.1) })
    expect(bar.measured).toBe(true)
    expect(bar.compactAt).toBeCloseTo(0.9)
  })

  it("splits by characters alone before Pi measured the tokens", () => {
    const bar = contextBar({ ...parsed(), usedTokens: null })
    expect(bar.measured).toBe(false)
    expect(bar.segments.map((segment) => segment.id)).toEqual(["system", "tools", "toolResults"])
    expect(bar.segments.reduce((sum, segment) => sum + segment.share, 0)).toBeCloseTo(1)
  })

  it("formats counts and shares", () => {
    expect([950, 11_500, 1_048_576].map(formatCount)).toEqual(["950", "11.5k", "1.05M"])
    expect([formatShare(1, 1_000), formatShare(37, 100), formatShare(0, 10)]).toEqual(["<1%", "37%", "0%"])
  })
})

describe("toolGroups", () => {
  const tools = (names: [string, number][], tokens: number): ContextCategory => ({
    id: "tools", label: "tools", group: "prompt", images: 0, tokens,
    chars: names.reduce((sum, [, chars]) => sum + chars, 0),
    items: names.map(([name, chars]) => ({ name, chars })),
  })

  it("splits built-in tools from MCP tools per server, tokens adding up to the tools part", () => {
    const category = tools([
      ["read", 100], ["mcp__gigachad__memory_store", 300], ["context_prune", 50],
      ["mcp__browser__open", 70], ["mcp__gigachad__factory", 400], ["mcp__browser__click", 80],
    ], 333)
    const groups = toolGroups(category)
    expect(groups.map((group) => [group.server, group.chars, group.items.map((item) => item.name)])).toEqual([
      [null, 150, ["read", "context_prune"]],
      ["gigachad", 700, ["factory", "memory_store"]],
      ["browser", 150, ["click", "open"]],
    ])
    expect(groups.reduce((sum, group) => sum + group.tokens, 0)).toBe(333)
    expect(groups.map((group) => group.tokens)).toEqual([50, 233, 50])
  })

  it("leaves no MCP group without an MCP tool", () => {
    const groups = toolGroups(tools([["read", 30], ["bash", 10]], 10))
    expect(groups.map((group) => [group.server, group.tokens])).toEqual([[null, 10]])
  })
})

describe("PiUsage with a breakdown", () => {
  afterEach(cleanup)

  const stats: PiSessionStats = { cost: 0.5, contextUsage: { tokens: 400, contextWindow: 1_000, percent: 40 } }

  it("opens the breakdown from the context readout and unfolds a part's items", () => {
    render(<PiUsage stats={stats} context={parsed() as ContextBreakdown} />)
    fireEvent.click(screen.getByRole("button", { name: /Context breakdown/ }))
    const panel = screen.getByRole("dialog", { name: "Context breakdown" })
    expect(within(panel).getByText("40.0%")).toBeTruthy()
    expect(within(panel).getByText("400 of 1k tokens")).toBeTruthy()
    // Empty parts are left out
    expect(within(panel).queryByText("skills")).toBeNull()
    expect(within(panel).getByText("Free space")).toBeTruthy()
    fireEvent.click(within(panel).getByRole("button", { name: "tools: about 120 tokens, 10 parts" }))
    expect(within(panel).getByText("tool0")).toBeTruthy()
    // Every part is listed, none folded into a count
    expect(within(panel).getByText("tool9")).toBeTruthy()
  })

  it("stays a plain readout without a breakdown", () => {
    const { container } = render(<PiUsage stats={stats} />)
    expect(screen.queryByRole("button")).toBeNull()
    expect(container.textContent).toContain("400 (40%)")
  })

  it("labels a tools part made only of one MCP server's tools", () => {
    const items = [{ name: "mcp__gigachad__factory", chars: 200 }]
    const breakdown = parseContextUsage(line({ ...BREAKDOWN, categories: [category("tools", "prompt", 200, { items })] }))!
    render(<PiUsage stats={stats} context={breakdown} />)
    fireEvent.click(screen.getByRole("button", { name: /Context breakdown/ }))
    fireEvent.click(screen.getByRole("button", { name: /^tools:/ }))
    expect(screen.getByText("MCP · gigachad")).toBeTruthy()
  })

  it("notes on the readout that a non-Pi harness reports the total only", () => {
    const { container } = render(<PiUsage stats={stats} harness="claude" />)
    expect(container.querySelector("[title]")?.getAttribute("title")).toMatch(/total only/)
  })

  it("unfolds MCP tools under their server", () => {
    const items = [{ name: "read", chars: 100 }, { name: "mcp__gigachad__factory", chars: 200 }]
    const breakdown = parseContextUsage(line({ ...BREAKDOWN, categories: [category("tools", "prompt", 300, { items })] }))!
    render(<PiUsage stats={stats} context={breakdown} />)
    fireEvent.click(screen.getByRole("button", { name: /Context breakdown/ }))
    fireEvent.click(screen.getByRole("button", { name: /^tools:/ }))
    const panel = screen.getByRole("dialog", { name: "Context breakdown" })
    expect(within(panel).getByText("Built-in")).toBeTruthy()
    expect(within(panel).getByText("MCP · gigachad")).toBeTruthy()
    expect(within(panel).getByText("factory")).toBeTruthy()
  })
})
