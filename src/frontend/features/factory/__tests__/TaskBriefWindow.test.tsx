import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { FactoryTask } from "@/lib/domain/factory"
import { factoryTask } from "./factoryTask"

/** What the core holds: tasks by repo, and the refusal of a `tasks.get` it cannot answer. */
const core = vi.hoisted(() => ({ tasksByRepo: new Map<string, FactoryTask[]>() }))
const api = vi.hoisted(() => ({
  callFactory: vi.fn(async (action: string, params: Record<string, unknown>) => {
    if (action === "tasks.list") return { tasks: core.tasksByRepo.get(params.repo as string) ?? [] }
    if (action === "waves.list") return { ...ANSWER_SAMPLES["waves.list"], waves: [] }
    if (action === "tasks.timeline") return { entries: [], next: 0 }
    if (action !== "tasks.get") throw new Error(`unexpected ${action}`)
    const task = [...core.tasksByRepo.values()].flat().find((one) => one.id === params.id)
    if (!task) throw new Error(`factory: not found: task ${params.id as string}`)
    return task
  }),
}))

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/pi/piSocket", () => ({ observePiSocket: () => () => {} }))
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <div>{content}</div> }))

import { TaskBriefWindow } from "@/features/factory/TaskBriefWindow"

const OPENER_REPO = "/git/memory-store"
const TASK_REPO = "/git/agent-factory"

afterEach(() => {
  cleanup()
  core.tasksByRepo.clear()
})

describe("TaskBriefWindow", () => {
  it("loads a task of another repo than the opener's, and opens it with its own repo", async () => {
    core.tasksByRepo.set(OPENER_REPO, [])
    core.tasksByRepo.set(TASK_REPO, [factoryTask("3fc2b3ea-task", { repo: TASK_REPO, title: "Handoff reaches the orchestrator" })])
    const onOpenTask = vi.fn()
    render(<TaskBriefWindow repo={OPENER_REPO} taskId="3fc2b3ea-task" onClose={vi.fn()} onOpenTask={onOpenTask} />)

    expect(await screen.findAllByText(/Handoff reaches the orchestrator/)).not.toHaveLength(0)
    fireEvent.click(screen.getByRole("button", { name: "Open task" }))
    expect(onOpenTask).toHaveBeenCalledWith(TASK_REPO, "3fc2b3ea-task")
  })

  it("says why a task cannot be loaded instead of loading forever", async () => {
    render(<TaskBriefWindow repo={OPENER_REPO} taskId="gone0001" onClose={vi.fn()} onOpenTask={vi.fn()} />)

    expect(await screen.findByText("factory: not found: task gone0001")).toBeTruthy()
    expect(screen.queryByText("Loading…")).toBeNull()
  })
})
