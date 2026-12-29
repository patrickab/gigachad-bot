// A row of `tasks.list` for the tests: the published samples have no answer of that action.
import type { FactoryTask } from "../factory"

/** A running fast-lane task. */
export function taskRow(fields: Partial<FactoryTask> = {}): FactoryTask {
  return {
    id: "task0001", repo: "/git/repo", title: "feat: the running task", role: "coder", createdAt: "2026-12-15T23:33:33.683Z", wave: null,
    origin: "session-1", state: "running", round: 1, reason: "start", at: "2026-12-15T23:33:37.443Z", question: null, running: true,
    interrupted: false, usage: { input: 28, output: 4100, cacheRead: 655_813, cacheWrite: 52_584, cost: 0.24 }, merged: null,
    actions: ["tasks.cancel", "tasks.message"], agents: { coder: { tier: "small", model: "anthropic/claude-sonnet-5-5" } }, ...fields,
  }
}
