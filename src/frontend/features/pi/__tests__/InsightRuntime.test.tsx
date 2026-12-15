// The runtime views: nulls read "not recorded", parts keep their order, an unknown gate kind shows raw, the gate breakdown expands.
import { afterEach, describe, expect, it } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { ParallelismInsight, RuntimeBreakdown } from "agent-factory/answers"
import { RuntimeViews } from "../InsightRuntime"

afterEach(cleanup)

const share = (ms: number) => ({ ms, share: ms / 600_000 })
const RUNTIME: RuntimeBreakdown = {
  wallMs: 600_000,
  parts: {
    landing: share(0), gateRun: share(150_000), orchestrating: share(0), agents: share(400_000), gateQueue: share(0),
    reviewWait: share(0), answerWait: share(0), slotWait: share(0), unaccounted: share(50_000),
  },
  gates: { task: { runs: 2, queueMs: 30_000, runMs: 100_000 }, nightly: { runs: 1, queueMs: 0, runMs: 50_000 } } as RuntimeBreakdown["gates"],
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

function renderViews(runtime: RuntimeBreakdown | null = RUNTIME, parallelism: ParallelismInsight = WAVE_PARALLELISM) {
  return render(<RuntimeViews runtime={runtime} parallelism={parallelism} isAllWaves={false} />)
}

describe("RuntimeViews", () => {
  it("reads a null runtime and null parallelism figures as not recorded", () => {
    const { container } = renderViews(null, NULL_PARALLELISM)

    expect(within(screen.getByTitle("wall time").parentElement!).getByText("not recorded")).toBeTruthy()
    expect(container.querySelector('[data-chart="stack"]')).toBeNull()
    const figures = ["Effective parallelism", "Coders running, average", "Coders running, peak"].map((label) => screen.getByLabelText(label).textContent)
    expect(figures).toEqual(["not recorded", "not recorded", "not recorded"])
  })

  it("shows the parts in their order and an unknown gate kind by its raw name", () => {
    const { container } = renderViews()

    const segmentLabels = [...container.querySelectorAll('[data-chart="segment"]')].map((segment) => segment.getAttribute("title")!.split(":")[0])
    expect(segmentLabels).toEqual([
      "landing", "gate run", "orchestrating", "agents running", "gate queue", "review wait", "answer wait", "slot wait", "unaccounted",
    ])
    fireEvent.click(screen.getByRole("button", { name: "Gate time by kind" }))
    expect(screen.getByRole("rowheader", { name: "nightly" })).toBeTruthy()
  })

  it("lists gate kinds, then the steps, once expanded", () => {
    renderViews()
    expect(screen.queryByRole("table", { name: "Gate time by kind" })).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "Gate time by kind" }))

    const table = screen.getByRole("table", { name: "Gate time by kind" })
    const rowLabels = within(table).getAllByRole("row").slice(1).map((row) => row.firstElementChild!.textContent)
    expect(rowLabels).toEqual(["task gate", "nightly", "lint", "types"])
  })
})
