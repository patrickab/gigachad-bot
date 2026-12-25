// @vitest-environment node
// Tests of the text a task's brief, messages and final message are copied as.
import { describe, expect, it } from "vitest"
import { taskBrief } from "@/features/factory/taskBrief"
import type { FactoryTimelineEntry } from "@/lib/domain/factory"

const entry = (minute: number, kind: string, data: object) => ({ at: `2026-01-01T10:${String(minute).padStart(2, "0")}:00Z`, kind, data }) as FactoryTimelineEntry

describe("taskBrief", () => {
  it("gives the brief, the final message of a finished task only, and what was said in order with one message per turn of the coder", () => {
    const entries = [
      entry(0, "task", { title: "t", request: "THE BRIEF" }),
      entry(0, "user", { text: "THE BRIEF" }),
      entry(1, "coder", { text: "reading" }),
      entry(2, "question", { text: "which branch?" }),
      entry(3, "user", { text: "master" }),
      entry(4, "coder", { text: "narration" }),
      entry(5, "coder", { text: "done, see the handoff" }),
      entry(6, "gate", { round: 1, argv: ["bun", "test"], exitCode: 1, outputTail: "1 failed" }),
      entry(7, "gate", { round: 2, argv: ["bun", "test"], exitCode: 0, outputTail: "ok" }),
      entry(8, "review", { round: 2, approved: false, findings: [{ file: "a.ts", line: 3, severity: "major", text: "wrong" }] }),
      entry(9, "coder", { text: "FINAL" }),
    ]
    const running = taskBrief({ state: "running", interrupted: false, question: null }, "FINAL", entries)
    expect(running).toContain("## Brief\n\nTHE BRIEF")
    expect(running).not.toContain("## Final message")
    expect(running).not.toContain("narration")
    expect(running.split("## Messages")[1]).not.toContain("THE BRIEF")
    const places = ["reading", "which branch?", "master", "done, see the handoff", "1 failed", "major `a.ts:3` wrong", "FINAL"].map((text) => running.indexOf(text, running.indexOf("## Messages")))
    expect(places.every((place) => place > 0)).toBe(true)
    expect([...places].sort((a, b) => a - b)).toEqual(places)
    expect(taskBrief({ state: "done", interrupted: false, question: null }, "FINAL", entries)).toContain("## Final message\n\nFINAL")
  })

  it("gives the task's last message as the final one, not the coder's last entry", () => {
    const entries = [entry(1, "coder", { text: "THE HANDOFF" }), entry(2, "coder", { text: "feat: add the button" })]
    const done = taskBrief({ state: "done", interrupted: false, question: null }, "THE HANDOFF", entries)
    expect(done).toContain("## Final message\n\nTHE HANDOFF\n\n## Messages")
  })
})
