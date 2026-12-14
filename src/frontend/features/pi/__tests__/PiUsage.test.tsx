import { afterEach, describe, expect, it } from "vitest"
import { cleanup, render } from "@testing-library/react"
import { PiComposerUsage, PiUsage } from "../PiTopBar"
import type { FactoryAgentRow } from "@/lib/domain/factory"
import type { PiSessionStats } from "../protocol"

afterEach(cleanup)

const stats = (tokens: PiSessionStats["tokens"]) => ({ cost: 0.16, subCost: 0.4, tokens }) as PiSessionStats

describe("the top bar usage element rendered from PiSessionStats", () => {
  const withContext = { ...stats({ input: 100, output: 5, cacheRead: 300, cacheWrite: 0 }), subActive: 2, contextUsage: { tokens: 450000, percent: 45, contextWindow: 1000000 } } as PiSessionStats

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

describe("the composer usage element rendered from PiSessionStats", () => {
  it("shows the cached share and the formatted cost", () => {
    const { container } = render(<PiComposerUsage stats={stats({ input: 100, output: 5, cacheRead: 300, cacheWrite: 0 })} />)
    expect(container.textContent).toContain("75% cached")
    expect(container.textContent).toContain("0.16$ (0.40$)")
  })

  it("shows no cached share without tokens", () => {
    const { container } = render(<PiComposerUsage stats={stats({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 })} />)
    expect(container.textContent).not.toContain("cached")
    expect(container.textContent).not.toContain("NaN")
    expect(container.textContent).toContain("0.16$ (0.40$)")
  })
})
