import { afterEach, describe, expect, it } from "vitest"
import { cleanup, render } from "@testing-library/react"
import { PiUsage, type PiUsageStats } from "../PiTopBar"
import type { FactoryAgentRow } from "@/lib/domain/factory"

afterEach(cleanup)

describe("the top bar usage element rendered from PiUsageStats", () => {
  const withContext: PiUsageStats = { subActive: 2, contextUsage: { tokens: 450000, percent: 45, contextWindow: 1000000 } }

  it("shows the context readout in its warning tone and the active subsessions, without cost or cached share", () => {
    const { container } = render(<PiUsage stats={withContext} />)
    expect(container.textContent).toContain("2")
    expect(container.textContent).toContain("450k (45%)")
    expect(container.querySelector(".text-warning")).not.toBeNull()
    expect(container.textContent).not.toContain("$")
    expect(container.textContent).not.toContain("cached")
  })

  it("shows the active count as plain text, with no popover trigger, without an agent window host", () => {
    const activeAgents = [{ id: "coder:a" }, { id: "coder:b" }] as unknown as readonly FactoryAgentRow[]
    const { container } = render(<PiUsage stats={withContext} activeAgents={activeAgents} />)
    expect(container.textContent).toContain("2")
    expect(container.querySelector("button")).toBeNull()
  })
})
