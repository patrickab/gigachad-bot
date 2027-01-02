// @vitest-environment node
import { RATE_LIMIT_WAIT_REASON } from "agent-factory/answers"
import { describe, it, expect } from "vitest"
import { BOARD_COLUMNS, shownState, statusTone, taskStatusLine, taskTone, WAITING_STATES } from "@/features/factory/states"
import { taskLook } from "@/features/factory/panel/taskLook"
import { TASK_STATE_LABELS, type FactoryTaskState } from "@/lib/domain/factory"

function task(state: FactoryTaskState | null, { running = false, interrupted = false, round = 1, reason = null }: { running?: boolean; interrupted?: boolean; round?: number; reason?: string | null } = {}) {
  return { state, round: state === null ? null : round, running, interrupted, reason }
}

describe("shownState", () => {
  it("shows a task without a factory state as starting", () => {
    expect(shownState(task(null))).toBe("starting")
    expect(shownState(task(null, { running: true }))).toBe("starting")
  })

  it("shows a task without a factory state the core reports interrupted as interrupted", () => {
    expect(shownState(task(null, { interrupted: true }))).toBe("interrupted")
  })

  it.each<FactoryTaskState>(["running", "merging"])("shows a %s task the core reports interrupted as interrupted", (state) => {
    expect(shownState(task(state, { interrupted: true }))).toBe("interrupted")
    expect(shownState(task(state, { running: true }))).toBe(state)
  })

  it.each<FactoryTaskState>(["waiting_answer", "blocked", "reviewing", "done", "cancelled"])("shows a %s task as it is", (state) => {
    expect(shownState(task(state))).toBe(state)
  })

  it("shows a state the factory no longer has, stored on an old task, as a neutral unknown state", () => {
    const oldTask = task("waiting_approve" as FactoryTaskState, { round: 2 })
    expect(shownState(oldTask)).toBe("unknown")
    expect(taskStatusLine(oldTask)).toBe("Unknown state · round 2")
    expect(taskTone(oldTask)).toBe("idle")
  })
})

it("shows a task that waits on someone as held up in the tree too, in the board's words", () => {
  expect(WAITING_STATES.map(taskLook)).toEqual(WAITING_STATES.map((state) => ({ label: TASK_STATE_LABELS[state], tone: "blocked" })))
})

describe("board columns", () => {
  it("gives every shown state a label and exactly one column", () => {
    const inColumns = BOARD_COLUMNS.flatMap((column) => column.states)
    expect(new Set(inColumns).size).toBe(inColumns.length)
    expect([...inColumns].sort()).toEqual(Object.keys(TASK_STATE_LABELS).sort())
  })
})

describe("task status", () => {
  it("names the state, and the round once one started", () => {
    expect(taskStatusLine(task(null))).toBe("Launching session")
    expect(taskStatusLine(task("running", { round: 0 }))).toBe("Working")
    expect(taskStatusLine(task("blocked", { round: 2 }))).toBe("Blocked · round 2")
    expect(taskStatusLine(task("merging", { round: 3, interrupted: true }))).toBe("Interrupted · round 3")
    expect(taskStatusLine(task("waiting_answer", { round: 1 }))).toBe("Waiting for supervisor · round 1")
    const reason = `${RATE_LIMIT_WAIT_REASON} until 2026-12-27 14:05 CET`
    expect(taskStatusLine(task("running", { round: 1, reason }))).toBe(`Working · round 1 · ${reason}`)
  })

  it("pulses the dot only while a runner holds the task", () => {
    expect(statusTone("running")).toBe("active")
    expect(taskTone(task("running", { running: true }))).toBe("active")
    expect(taskTone(task(null, { running: true }))).toBe("active")
    expect(taskTone(task("reviewing", { running: true }))).toBe("landing")
    expect(taskTone(task("merging", { running: true }))).toBe("landing")
    expect(taskTone(task("merging"))).toBe("ready")
    expect(taskTone(task(null))).toBe("ready")
    expect(taskTone(task("running", { interrupted: true }))).toBe("attention")
    expect(taskTone(task("blocked"))).toBe("attention")
    expect(taskTone(task("waiting_answer"))).toBe("attention")
    expect(taskTone(task("done"))).toBe("done")
    expect(taskTone(task("cancelled"))).toBe("idle")
  })
})
