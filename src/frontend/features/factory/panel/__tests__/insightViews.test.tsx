// Tests of the analytics page's `Insight*` views and the charts they share.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type {
  AgentType, ErrorLog, HandOverCounts, InsightLane, Insights, OrchestrationOverhead, ParallelismInsight, ProviderEventKind, RoleContext, RoleWaiting, RuntimeBreakdown,
  SpecificationOutcome, ToolFailures, ToolInputShare,
} from "agent-factory/answers"
import { CAPTURED_INSIGHTS_ALL } from "@/lib/domain/__tests__/insightsCaptured"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { BlockerViews, ErrorLogView } from "../InsightBlockers"
import { BarChart, DistributionChart, NOT_RECORDED, StackedBarChart, TrendChart, type ChartRow, type StackedRow } from "../InsightCharts"
import { ContextViews } from "../InsightContext"
import { RuntimeViews } from "../InsightRuntime"
import { SpecificationsTable } from "../InsightSpecifications"
import { StandstillViews } from "../InsightStandstills"
import { InsightSwimlanes } from "../InsightSwimlanes"
import { WaveAnalytics } from "../WaveAnalytics"

const api = vi.hoisted(() => ({ callFactory: vi.fn<() => Promise<unknown>>() }))
vi.mock("@/lib/client/api", () => api)

afterEach(cleanup)

const formatValue = (value: number) => `${value}s`

function chartRow(label: string, value: number | null, extra: Partial<ChartRow> = {}): ChartRow {
  return { key: label, label, value, ...extra }
}

function rowLine(label: string): HTMLElement {
  return screen.getByRole("group", { name: label })
}

describe("BarChart", () => {
  it("shows a null value as unknown and draws no bar for it", () => {
    const { container } = render(<BarChart title="Cost" rows={[chartRow("coder", 4), chartRow("reviewer", null)]} formatValue={formatValue} />)

    expect(within(rowLine("reviewer")).getByText("unknown")).toBeTruthy()
    expect(rowLine("reviewer").querySelector('[data-chart="bar"]')).toBeNull()
    expect(within(rowLine("coder")).getByText("4s")).toBeTruthy()
    expect(container.querySelectorAll('[data-chart="bar"]')).toHaveLength(1)
  })
})

describe("DistributionChart", () => {
  const box = { min: 1, q1: 2, median: 3, q3: 4, max: 9, low: 1, high: 5 }

  it("toggles one chart alone between bars and box plots, whose outlier points call onSelect", () => {
    const onSelect = vi.fn()
    const rows = [
      chartRow("coder", 3, { distribution: box, outliers: [{ key: "coder:a", label: "a", value: 9, onSelect }] }),
      chartRow("reviewer", 2, { distribution: null }),
    ]
    render(
      <>
        <DistributionChart title="Wall time" rows={rows} formatValue={formatValue} />
        <DistributionChart title="Output" rows={rows} formatValue={formatValue} />
      </>,
    )
    const [wallTimeToggle, outputToggle] = screen.getAllByRole("button", { name: "Box plots" })
    expect(screen.queryByRole("button", { name: "a: 9s" })).toBeNull()

    fireEvent.click(wallTimeToggle)

    expect(wallTimeToggle.getAttribute("aria-pressed")).toBe("true")
    expect(outputToggle.getAttribute("aria-pressed")).toBe("false")
    expect(screen.getAllByRole("button", { name: "a: 9s" })).toHaveLength(1)
    expect(within(screen.getAllByRole("group", { name: "reviewer" })[0]).getByText("unknown")).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: "a: 9s" }))
    expect(onSelect).toHaveBeenCalledTimes(1)

    fireEvent.click(wallTimeToggle)
    expect(screen.queryByRole("button", { name: "a: 9s" })).toBeNull()
  })
})

describe("StackedBarChart", () => {
  const rows: StackedRow[] = [
    { key: "coder", label: "coder", segments: [{ key: "input", label: "Input", value: 6 }, { key: "output", label: "Output", value: 2 }], figure: "42%" },
    { key: "reviewer", label: "reviewer", segments: [{ key: "input", label: "Input", value: 4 }] },
    { key: "scout", label: "scout", segments: null },
  ]

  it("shows null segments as not recorded and draws no bar for them", () => {
    render(<StackedBarChart title="Context" rows={rows} formatValue={formatValue} />)

    expect(within(rowLine("scout")).getByText("not recorded")).toBeTruthy()
    expect(rowLine("scout").querySelector('[data-chart="stack"]')).toBeNull()
  })

  it("scales row lengths to the largest row sum", () => {
    render(<StackedBarChart title="Context" rows={rows} formatValue={formatValue} />)

    const stackWidth = (label: string) => (rowLine(label).querySelector('[data-chart="stack"]') as HTMLElement).style.width
    expect([stackWidth("coder"), stackWidth("reviewer")]).toEqual(["100%", "50%"])
  })

  it("exposes each segment's label and formatted value by name", () => {
    render(<StackedBarChart title="Context" rows={rows} formatValue={formatValue} />)

    const coderSegments = [...rowLine("coder").querySelectorAll('[data-chart="segment"]')].map((segment) => segment.getAttribute("aria-label"))
    expect(coderSegments).toEqual(["Input: 6s", "Output: 2s"])
  })
})

describe("TrendChart", () => {
  it("leaves a gap at a null point instead of drawing it as 0", () => {
    const points = [1, 2, null, 4, 5].map((value, index) => ({ key: `plan-${index}`, label: `plan-${index}`, value }))
    const { container } = render(<TrendChart title="Cost per task" points={points} formatValue={formatValue} />)

    const lines = [...container.querySelectorAll("polyline")].map((line) => line.getAttribute("points")!.split(" ").length)
    expect(lines).toEqual([2, 2])
    expect(container.querySelectorAll("circle")).toHaveLength(4)
    expect(screen.getByRole("img").getAttribute("aria-label")).toContain("plan-2: unknown")
  })
})

const NULL_OVERHEAD: OrchestrationOverhead = { cost: null, costShare: null, output: 0, outputShare: null, firstTask: { median: null, waves: [] } }
const CODER_TOKENS = { uncached: 10, cacheRead: 30, output: 5 }

function renderContextViews(context: Partial<Record<AgentType, RoleContext>>, toolInput: Partial<Record<AgentType, ToolInputShare[]>> = {}) {
  return render(<ContextViews context={context} toolInput={toolInput} overhead={NULL_OVERHEAD} isAllWaves={false} />)
}

function chart(title: string): HTMLElement {
  return screen.getByText(title).closest("figure")!
}

function roleLine(chartTitle: string, role: string): HTMLElement {
  return within(chart(chartTitle)).getByRole("group", { name: role })
}

describe("ContextViews", () => {
  it("reads null medians, launch, cache share and overhead as not recorded and draws no bar for them", () => {
    const unrecorded: RoleContext = { tokens: CODER_TOKENS, medianPerAgent: null, cacheShare: null, launch: null }
    renderContextViews({ coder: unrecorded })

    for (const title of ["Context per agent, median tokens", "Launch context"]) {
      expect(within(roleLine(title, "coder")).getByText("not recorded")).toBeTruthy()
      expect(roleLine(title, "coder").querySelector('[data-chart="stack"]')).toBeNull()
    }
    const overhead = chart("Orchestration overhead")
    expect(within(overhead).getAllByText("not recorded")).toHaveLength(2)
    expect(within(overhead).getByText("output not recorded")).toBeTruthy()
  })

  it("shows the cache share as the token bar's figure", () => {
    const recorded: RoleContext = { tokens: CODER_TOKENS, medianPerAgent: CODER_TOKENS, cacheShare: 0.75, launch: null }
    renderContextViews({ coder: recorded })

    expect(within(roleLine("Context per agent, median tokens", "coder")).getByText("75%")).toBeTruthy()
  })

  it("shows each launch part under its label with its exact characters, the launches as figure", () => {
    const chars = { systemPrompt: 1200, brief: 800, map: 0, contracts: 0, other: 0 }
    const share = { systemPrompt: 0.6, brief: 0.4, map: 0, contracts: 0, other: 0 }
    renderContextViews({ coder: { tokens: CODER_TOKENS, medianPerAgent: null, cacheShare: null, launch: { launches: 2, chars, share } } })

    const launchLine = roleLine("Launch context", "coder")
    expect(launchLine.querySelector('[aria-label="system prompt: 1,200 chars"]')).not.toBeNull()
    expect(launchLine.querySelector('[aria-label="brief: 800 chars"]')).not.toBeNull()
    expect(within(launchLine).getByText("2 launches")).toBeTruthy()
  })

  it("names the largest tools and sums the rest into one other segment", () => {
    const tools = [
      { tool: "read", inTokens: 40, share: 0.4 },
      { tool: "bash", inTokens: 30, share: 0.3 },
      { tool: "grep", inTokens: 10, share: 0.1 },
      { tool: "find", inTokens: 10, share: 0.1 },
      { tool: "ls", inTokens: 10, share: 0.1 },
    ]
    renderContextViews({}, { coder: tools })

    const segments = [...roleLine("Tool results in input", "coder").querySelectorAll('[data-chart="segment"]')]
    expect(segments.map((segment) => segment.getAttribute("aria-label"))).toEqual(["read: 40%", "bash: 30%", "grep: 10%", "other: 20%"])
    expect(within(roleLine("Tool results in input", "coder")).getByText("100")).toBeTruthy()
  })
})

const share = (ms: number) => ({ ms, share: ms / 600_000 })
const RUNTIME: RuntimeBreakdown = {
  wallMs: 600_000,
  parts: {
    landing: share(0), gateRun: share(150_000), orchestrating: share(0), agents: share(400_000), gateQueue: share(0),
    reviewWait: share(0), answerWait: share(0), slotWait: share(0), unaccounted: share(50_000),
  },
  gates: { task: { runs: 2, failed: 0, queueMs: 30_000, runMs: 100_000 }, merge_batch: { runs: 5, failed: 1, queueMs: 0, runMs: 50_000 }, nightly: { runs: 1, failed: 0, queueMs: 0, runMs: 50_000 } } as RuntimeBreakdown["gates"],
  steps: [{ name: "lint", runs: 2, ms: 40_000 }, { name: "types", runs: 2, ms: 60_000 }],
}
const WAVE_PARALLELISM: ParallelismInsight = {
  waves: [{ wave: "w1", tag: "t/w1", agentMs: 1_500_000, wallMs: 600_000, effective: 2.5, codersAverage: 1.8, codersPeak: 4 }],
  box: null,
}
const NULL_PARALLELISM: ParallelismInsight = {
  waves: [{ wave: "w1", tag: "t/w1", agentMs: null, wallMs: 600_000, effective: null, codersAverage: null, codersPeak: null }],
  box: null,
}

function renderRuntimeViews(runtime: RuntimeBreakdown | null = RUNTIME, parallelism: ParallelismInsight = WAVE_PARALLELISM, isAllWaves = false) {
  return render(<RuntimeViews runtime={runtime} parallelism={parallelism} isAllWaves={isAllWaves} />)
}

function coderFigures(): (string | null)[] {
  return ["Coders running, average", "Coders running, peak"].map((label) => screen.getByLabelText(label).textContent)
}

describe("RuntimeViews", () => {
  it("reads a null runtime and null parallelism figures as not recorded", () => {
    const { container } = renderRuntimeViews(null, NULL_PARALLELISM)

    expect(within(screen.getByRole("group", { name: "wall time" })).getByText("not recorded")).toBeTruthy()
    expect(container.querySelector('[data-chart="stack"]')).toBeNull()
    const figures = ["Effective parallelism", "Coders running, average", "Coders running, peak"].map((label) => screen.getByLabelText(label).textContent)
    expect(figures).toEqual(["not recorded", "not recorded", "not recorded"])
  })

  const [recordedWave] = WAVE_PARALLELISM.waves
  const [unrecordedWave] = NULL_PARALLELISM.waves

  it.each([
    ["the median average and highest peak of the recorded waves", [
      unrecordedWave,
      { ...recordedWave, codersAverage: 1, codersPeak: 6 },
      { ...recordedWave, codersAverage: 5, codersPeak: 3 },
      { ...recordedWave, codersAverage: 2, codersPeak: 2 },
    ], ["2.0", "6"]],
    ["the mean of the two middle averages", [
      { ...recordedWave, codersAverage: 1, codersPeak: 1 },
      { ...recordedWave, codersAverage: 2, codersPeak: 2 },
    ], ["1.5", "2"]],
    ["not recorded without a recorded wave", [unrecordedWave], ["not recorded", "not recorded"]],
  ])("shows for all waves %s", (_case, waves, figures) => {
    renderRuntimeViews(null, { waves, box: null }, true)

    expect(coderFigures()).toEqual(figures)
  })

  it("shows the parts in their order and an unknown gate kind by its raw name", () => {
    const { container } = renderRuntimeViews()

    const segmentLabels = [...container.querySelectorAll('[data-chart="segment"]')].map((segment) => segment.getAttribute("aria-label")!.split(":")[0])
    expect(segmentLabels).toEqual([
      "landing", "gate run", "orchestrating", "agents running", "gate queue", "review wait", "answer wait", "slot wait", "unaccounted",
    ])
    fireEvent.click(screen.getByRole("button", { name: "Gate time by kind" }))
    expect(screen.getByRole("rowheader", { name: "nightly" })).toBeTruthy()
    const batchRow = screen.getByRole("rowheader", { name: "merge batch" }).closest("tr")!
    expect([...batchRow.querySelectorAll("td")].slice(0, 2).map((cell) => cell.textContent)).toEqual(["5", "1"])
  })

  it("lists gate kinds, then the steps, once expanded", () => {
    renderRuntimeViews()
    expect(screen.queryByRole("table", { name: "Gate time by kind" })).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "Gate time by kind" }))

    const table = screen.getByRole("table", { name: "Gate time by kind" })
    const rowLabels = within(table).getAllByRole("row").slice(1).map((row) => row.firstElementChild!.textContent)
    expect(rowLabels).toEqual(["task gate", "merge batch", "nightly", "lint", "types"])
  })
})

const TOOL_NAMES = ["bash", "edit", "read", "write", "grep", "find", "ls"]

describe("BlockerViews", () => {
  it("reads a null waiting share and no tool-failure log as not recorded", () => {
    const waiting: RoleWaiting = { waitingMs: 0, wallMs: 0, share: null, top: [] }
    render(<BlockerViews failures={null} waiting={{ coder: waiting }} openAgentWindow={null} />)

    expect(screen.getAllByText("not recorded")).toHaveLength(2)
    expect(document.querySelector('[data-chart="bar"]')).toBeNull()
  })

  it("shows five tools until the disclosure opens", () => {
    const failures: ToolFailures[] = TOOL_NAMES.map((tool, index) => ({ tool, failures: 10 - index, byRole: { coder: 10 - index } }))
    render(<BlockerViews failures={failures} waiting={{}} openAgentWindow={null} />)
    const table = screen.getByRole("table", { name: "Failed calls" })
    const toolRowCount = () => within(table).getAllByRole("row").length - 1

    expect(toolRowCount()).toBe(5)
    fireEvent.click(screen.getByRole("button", { expanded: false }))
    expect(toolRowCount()).toBe(TOOL_NAMES.length)
  })

  it("opens a top waiting agent's window", () => {
    const openAgentWindow = vi.fn()
    const waiting: RoleWaiting = {
      waitingMs: 60_000, wallMs: 120_000, share: 0.5,
      top: [{ agent: "coder:task0001", name: "parser", wave: "w1", tag: "t/w1", waitingMs: 60_000, share: 0.5 }],
    }
    render(<BlockerViews failures={[]} waiting={{ coder: waiting }} openAgentWindow={openAgentWindow} />)

    fireEvent.click(screen.getByRole("button", { name: /parser/ }))
    expect(openAgentWindow).toHaveBeenCalledWith("coder:task0001")
  })
})

describe("ErrorLogView", () => {
  it("reads a null error log as not recorded", () => {
    render(<ErrorLogView errors={null} openAgentWindow={null} />)

    expect(screen.getByText("not recorded")).toBeTruthy()
  })

  it("shows an unknown kind by its raw name and opens an event's agent", () => {
    const openAgentWindow = vi.fn()
    const unknownKind = "quota_exceeded" as ProviderEventKind
    const errors: ErrorLog = {
      byKind: { [unknownKind]: 1 },
      byProvider: { anthropic: 1 },
      incidents: 0,
      rows: [{
        at: "2025-01-01T12:00:00.000Z", agent: "coder:task0001", role: "coder", wave: "w1", model: "opus", provider: "anthropic",
        kind: unknownKind, message: "quota", latencyMs: null,
      }],
    }
    render(<ErrorLogView errors={errors} openAgentWindow={openAgentWindow} />)

    expect(screen.getAllByText(/quota_exceeded/).length).toBeGreaterThan(0)
    fireEvent.click(screen.getByRole("button", { name: "coder:task0001" }))
    expect(openAgentWindow).toHaveBeenCalledWith("coder:task0001")
  })
})

const INPUTS: NonNullable<SpecificationOutcome["inputs"]> = {
  at: "2025-01-01T10:00:00.000Z", requirements: 3, textChars: 1_000, estimate: "1h",
  repo: { sourceFiles: 40, sourceChars: 20_000, map: { unexplored: 1, stale: 0, check: 0, current: 3 } },
}

function specification(id: string, figures: Partial<SpecificationOutcome>): SpecificationOutcome {
  return { plan: "p1", id, inputs: INPUTS, waves: 1, tasks: 3, rounds: 2, cost: 2, durationMs: 60_000, ...figures }
}

const SPECIFICATIONS = [
  specification("cheap", { cost: 1 }),
  specification("unpriced", { cost: null }),
  specification("dear", { cost: 5 }),
]

function titlesInOrder(): string[] {
  return screen.getAllByRole("row").slice(1).map((row) => within(row).getAllByRole("cell")[0].textContent ?? "")
}

describe("SpecificationsTable", () => {
  it("sorts by a header click ascending, then descending, then back, nulls last both ways", () => {
    render(<SpecificationsTable specifications={SPECIFICATIONS} />)
    const costHeader = screen.getByRole("columnheader", { name: "Cost" })

    fireEvent.click(costHeader)
    expect(titlesInOrder()).toEqual(["cheap", "dear", "unpriced"])
    fireEvent.click(costHeader)
    expect(titlesInOrder()).toEqual(["dear", "cheap", "unpriced"])
    fireEvent.click(costHeader)
    expect(titlesInOrder()).toEqual(["cheap", "unpriced", "dear"])
  })

  it("reads null inputs and outcomes as not recorded", () => {
    const unrecorded = specification("bare", { inputs: null, cost: null, durationMs: null })
    render(<SpecificationsTable specifications={[unrecorded]} />)

    const cells = within(screen.getAllByRole("row")[1]).getAllByRole("cell").slice(1).map((cell) => cell.textContent)
    expect(cells).toEqual([...Array(8).fill(NOT_RECORDED), "1", "2", "3"])
  })

  it("renders nothing for one wave (null) or without specifications", () => {
    const { container: oneWave } = render(<SpecificationsTable specifications={null} />)
    const { container: empty } = render(<SpecificationsTable specifications={[]} />)

    expect(oneWave.innerHTML).toBe("")
    expect(empty.innerHTML).toBe("")
  })
})

function standstillsOf(answer: unknown) {
  const parsed = parseFactoryAnswer("insights", answer)
  if (!parsed.ok) throw new Error(parsed.problem)
  return parsed.answer.standstills
}

describe("StandstillViews", () => {
  it("shows the captured answer's causes with number and time under their plan and week", () => {
    render(<StandstillViews standstills={standstillsOf(CAPTURED_INSIGHTS_ALL)} />)

    const rows = within(screen.getByRole("table")).getAllByRole("row").slice(1)
    expect(rows.map((row) => [...row.children].map((cell) => cell.textContent))).toEqual([
      ["2024-12-30 agent-factory/waves"],
      ["task stopped", "1", "20m 0s"],
    ])
    expect(screen.getByText(/^Not covered: 1 wave /)).toBeTruthy()
  })

  it("sums a week over its plans and causes, newest week first", () => {
    const figure = { plan: "a", week: "2025-01-06", cause: "gates", count: 1, ms: 60_000 } as const
    const figures = [{ ...figure, week: "2024-12-30", ms: 600_000 }, { ...figure, plan: "b", ms: 120_000 }, figure, { ...figure, cause: "infra" as const }]
    render(<StandstillViews standstills={{ coveredWaves: 4, uncoveredWaves: 0, figures }} />)

    expect(within(rowLine("2025-01-06")).getByText("4m 0s")).toBeTruthy()
    expect([...rowLine("2025-01-06").querySelectorAll('[data-chart="segment"]')].map((segment) => segment.getAttribute("aria-label")))
      .toEqual(["gates failed: 3m 0s", "infrastructure: 1m 0s"])
    const planWeeks = [...document.querySelectorAll('th[scope="rowgroup"]')].map((header) => header.textContent)
    expect(planWeeks).toEqual(["2025-01-06 b", "2025-01-06 a", "2024-12-30 a"])
  })

  it("reads an answer covering no wave as not recorded", () => {
    render(<StandstillViews standstills={{ coveredWaves: 0, uncoveredWaves: 3, figures: [] }} />)

    expect(screen.getByText(NOT_RECORDED)).toBeTruthy()
    expect(screen.queryByRole("table")).toBeNull()
  })

  it("says that covered waves had no standstill", () => {
    render(<StandstillViews standstills={{ coveredWaves: 5, uncoveredWaves: 0, figures: [] }} />)

    expect(screen.getByText("No standstill recorded in 5 waves.")).toBeTruthy()
  })
})

describe("Hand-overs", () => {
  const TEXT: HandOverCounts = { expected: 9, accepted: 7, missing: 2, malformed: 3, refused: null, failed: 1 }
  const TOOL: HandOverCounts = { expected: 5, accepted: 4, missing: 0, malformed: 1, refused: 2, failed: 0 }

  async function renderPage(handOvers: Insights["handOvers"]) {
    api.callFactory.mockResolvedValue({ ...ANSWER_SAMPLES.insights, summary: undefined, handOvers })
    render(<WaveAnalytics waves={[]} />)
    await screen.findByRole("region", { name: "Headline" })
  }

  function pathRows(role: string): (string | null)[][] {
    const rows = within(screen.getByRole("rowgroup", { name: role })).getAllByRole("row").slice(1)
    return rows.map((row) => [...row.children].map((cell) => cell.textContent))
  }

  it("shows the counts of each used path under its role, a null count as unknown", async () => {
    await renderPage({ planner: { text: TEXT, tool: TOOL }, reviewer: { text: null, tool: TOOL }, scout: { text: null, tool: null } })

    const toolRow = ["tool", "5", "4", "0", "1", "2", "0"]
    expect(pathRows("planner")).toEqual([["text", "9", "7", "2", "3", "unknown", "1"], toolRow])
    expect(pathRows("reviewer")).toEqual([toolRow])
    expect(screen.queryByRole("rowgroup", { name: "scout" })).toBeNull()
  })

  it.each([
    ["without handOvers", undefined],
    ["without a role", {}],
    ["whose roles used no path", { planner: { text: null, tool: null } }],
  ])("renders no section for an answer %s", async (_case, handOvers) => {
    await renderPage(handOvers)

    expect(screen.queryByRole("region", { name: "Hand-overs" })).toBeNull()
  })
})

const LANES: InsightLane[] = [
  { agent: "coder:a", role: "coder", name: "parser", startMs: 0, endMs: 300_000 },
  { agent: "scout:s", role: "scout", name: "where", startMs: 100_000, endMs: null },
  { agent: "coder:b", role: "coder", name: "printer", startMs: 300_000, endMs: 600_000 },
  { agent: "reviewer:w", role: "reviewer", name: "reviewer", startMs: 450_000, endMs: 600_000 },
]

describe("InsightSwimlanes", () => {
  it("groups lanes by role in order of first appearance", () => {
    const { container } = render(<InsightSwimlanes lanes={LANES} openAgentWindow={null} />)

    const roles = [...container.querySelectorAll("figure > div > span.text-ink-faint:first-child")].map((role) => role.textContent)
    expect(roles).toEqual(["coder", "scout", "reviewer"])
  })

  it("places lanes on an axis from the wave's start to the latest end, figures their length", () => {
    const { container } = render(<InsightSwimlanes lanes={LANES} openAgentWindow={null} />)

    const bars = [...container.querySelectorAll<HTMLElement>('[data-chart="lane"]')]
    expect(bars.map((bar) => [bar.style.left, bar.style.width])).toEqual([["0%", "50%"], ["50%", "50%"], ["16.666666666666664%", "0%"], ["75%", "25%"]])
    expect(screen.getByRole("group", { name: /^printer: / }).textContent).toContain("5m")
  })

  it("reads a lane without an end as unknown", () => {
    render(<InsightSwimlanes lanes={LANES} openAgentWindow={null} />)

    expect(screen.getByRole("group", { name: /^where: .* end unknown, unknown$/ }).textContent).toContain("unknown")
  })

  it("opens the agent window of a clicked lane", () => {
    const openAgentWindow = vi.fn()
    render(<InsightSwimlanes lanes={LANES} openAgentWindow={openAgentWindow} />)

    fireEvent.click(screen.getByRole("button", { name: /^Open parser:/ }))

    expect(openAgentWindow).toHaveBeenCalledWith("coder:a")
  })
})
