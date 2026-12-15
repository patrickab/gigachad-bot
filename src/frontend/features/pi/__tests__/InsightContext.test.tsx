// The context views: null figures read "not recorded", launch parts by their labels, the tool tail sums into "other".
import { afterEach, describe, expect, it } from "vitest"
import { cleanup, render, screen, within } from "@testing-library/react"
import type { AgentType, OrchestrationOverhead, RoleContext, ToolInputShare } from "agent-factory/answers"
import { ContextViews } from "../InsightContext"

afterEach(cleanup)

const NULL_OVERHEAD: OrchestrationOverhead = { cost: null, costShare: null, output: 0, outputShare: null, firstTask: { median: null, waves: [] } }
const CODER_TOKENS = { uncached: 10, cacheRead: 30, output: 5 }

function renderViews(context: Partial<Record<AgentType, RoleContext>>, toolInput: Partial<Record<AgentType, ToolInputShare[]>> = {}) {
  return render(<ContextViews context={context} toolInput={toolInput} overhead={NULL_OVERHEAD} isAllWaves={false} />)
}

function chart(title: string): HTMLElement {
  return screen.getByText(title).closest("figure")!
}

function roleLine(chartTitle: string, role: string): HTMLElement {
  return within(chart(chartTitle)).getByTitle(role).parentElement!
}

describe("ContextViews", () => {
  it("reads null medians, launch, cache share and overhead as not recorded and draws no bar for them", () => {
    const unrecorded: RoleContext = { tokens: CODER_TOKENS, medianPerAgent: null, cacheShare: null, launch: null }
    renderViews({ coder: unrecorded })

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
    renderViews({ coder: recorded })

    expect(within(roleLine("Context per agent, median tokens", "coder")).getByText("75%")).toBeTruthy()
  })

  it("shows each launch part under its label with its exact characters, the launches as figure", () => {
    const chars = { systemPrompt: 1200, brief: 800, map: 0, contracts: 0, other: 0 }
    const share = { systemPrompt: 0.6, brief: 0.4, map: 0, contracts: 0, other: 0 }
    renderViews({ coder: { tokens: CODER_TOKENS, medianPerAgent: null, cacheShare: null, launch: { launches: 2, chars, share } } })

    const launchLine = roleLine("Launch context", "coder")
    expect(launchLine.querySelector('[title="system prompt: 1,200 chars"]')).not.toBeNull()
    expect(launchLine.querySelector('[title="brief: 800 chars"]')).not.toBeNull()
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
    renderViews({}, { coder: tools })

    const segments = [...roleLine("Tool results in input", "coder").querySelectorAll('[data-chart="segment"]')]
    expect(segments.map((segment) => segment.getAttribute("title"))).toEqual(["read: 40%", "bash: 30%", "grep: 10%", "other: 20%"])
  })
})
