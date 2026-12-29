// @vitest-environment node
import { describe, expect, it } from "vitest"
import { taskBrief } from "@/features/factory/taskBrief"
import type { FactoryTimelineEntry } from "@/lib/domain/factory"

const entry = (minute: number, kind: string, data: object) => ({ at: `2026-01-01T10:${String(minute).padStart(2, "0")}:00Z`, kind, data }) as FactoryTimelineEntry

describe("taskBrief", () => {
  it("gives the task's last message as the final one once it is finished, not the coder's last entry", () => {
    const entries = [entry(1, "coder", { text: "THE HANDOFF" }), entry(2, "coder", { text: "feat: add the button" })]
    const brief = (state: "running" | "done") => taskBrief({ state, interrupted: false, question: null }, "THE HANDOFF", entries)
    expect(brief("running")).not.toContain("## Final message")
    expect(brief("done")).toContain("## Final message\n\nTHE HANDOFF\n\n## Messages")
  })
})
