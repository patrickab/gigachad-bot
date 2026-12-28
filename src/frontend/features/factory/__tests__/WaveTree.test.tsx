// Tests of the wave tree: tracks and milestones from the waves' tags with their sums, a wave's board column, and the containers
// drawn, an open one with what `waves.get` answers.
import { beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"

const api = vi.hoisted(() => ({ callFactory: vi.fn<(action: string, params: { id: string }) => Promise<unknown>>() }))

vi.mock("@/lib/client/api", () => api)

import { WaveContainers } from "@/features/factory/WaveTree"
import { waveStageLabel } from "@/lib/domain/factory"
import { treeOfWaves, waveColumn, type WaveGroup } from "@/features/factory/waveTree"
import type { FactoryBoardWave, FactoryTask, FactoryWave, FactoryWaveReview, FactoryWaveStage } from "@/lib/domain/factory"
import { factoryTask, factoryWave } from "./factoryTask"

beforeEach(() => { api.callFactory.mockReset() })

/** The waves' containers, open unless `defaultOpen` is false, `done` their done tasks; `waves.get` answers each wave whole. */
function renderTree(waves: (FactoryWave & FactoryBoardWave)[], done: FactoryTask[] = [], onOpenSession = vi.fn<(sessionId: string) => void>(), defaultOpen = true) {
  api.callFactory.mockImplementation(async (action, { id }) => {
    if (action !== "waves.get") throw new Error(`unexpected ${action}`)
    return { wave: waves.find((wave) => wave.id === id), agents: [], unknown: [] }
  })
  const doneTasks = new Map<string, FactoryTask[]>()
  for (const task of done) doneTasks.set(task.wave!, [...(doneTasks.get(task.wave!) ?? []), task])
  return render(
    <WaveContainers
      group={treeOfWaves(waves)}
      doneTasks={doneTasks}
      renderTask={(task) => <button type="button">{task.title}</button>}
      onOpenSession={onOpenSession}
      defaultOpen={defaultOpen}
    />,
  )
}

/** The header of the container named `name`. */
function header(name: string) {
  return within(screen.getByRole("group", { name })).getAllByRole("button")[0]
}

const USAGE = { input: 1200, output: 300, cacheRead: 0, cacheWrite: 0, cost: 0.05 }

function review(fields: Partial<FactoryWaveReview> = {}): FactoryWaveReview {
  return { round: 1, at: "2026-01-01T01:00:00Z", sessionId: null, agent: { tier: "huge", model: "claude-opus", thinking: null }, verdict: "approved", status: "ok", findings: [], usage: USAGE, wallMs: 65_000, ...fields }
}

describe("WaveContainers", () => {
  it("orders a wave's header: title and count on one row, then stage and usage", () => {
    renderTree([factoryWave("a", { tag: "w1", title: "Wave one", counts: { total: 5, done: 1 }, usage: { input: 50_000, output: 12_000, cacheRead: 5000, cacheWrite: 0, cost: 3.5 } })])
    const title = header("Wave one")
    expect(title.textContent).toMatch(/^Wave one1\/5$/)
    const stage = screen.getByLabelText("Tokens and cost")
    expect(stage).toHaveTextContent("↑55.0k ↓12.0k · $3.50")
    expect(title.compareDocumentPosition(stage) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it("heads a wave with done/total, its title, stage and usage, and a milestone with merged/waves and summed usage", () => {
    renderTree([
      factoryWave("a", { tag: "plugin/m1/w1", title: "Board shows waves", stage: "reviewing", counts: { total: 8, done: 5 }, usage: { input: 1500, output: 500, cacheRead: 0, cacheWrite: 0, cost: 0.42 } }),
      factoryWave("b", { tag: "plugin/m1/w2", title: "Second", stage: "merged", counts: { total: 2, done: 2 }, usage: { input: 0, output: 1000, cacheRead: 0, cacheWrite: 0, cost: 0.08 } }),
    ])
    const track = header("plugin")
    expect(within(track).getByLabelText("Progress")).toHaveTextContent("1/2")
    expect(within(screen.getByRole("group", { name: "plugin" })).getAllByLabelText("Tokens and cost")[0]).toHaveTextContent("↑1.5k ↓1.5k · $0.50")
    expect(within(header("m1")).getByLabelText("Progress")).toHaveTextContent("1/2")

    const wave = header("Board shows waves")
    expect(wave).toHaveTextContent("Board shows waves")
    expect(within(wave).getByLabelText("Progress")).toHaveTextContent("5/8")
    const frame = within(screen.getByRole("group", { name: "Board shows waves" }))
    expect(frame.getByLabelText("Stage")).toHaveTextContent("reviewing")
    expect(frame.getByLabelText("Tokens and cost")).toHaveTextContent("↑1.5k ↓500 · $0.42")
  })

  it("draws a wave alone in its track without the track's frame, two waves with it", () => {
    const { unmount } = renderTree([factoryWave("a", { tag: "plugin/w1", title: "Only wave" })])
    expect(screen.getByRole("group", { name: "Only wave" })).toBeTruthy()
    expect(screen.queryByRole("group", { name: "plugin" })).toBeNull()
    unmount()
    renderTree([factoryWave("a", { tag: "plugin/w1", title: "First" }), factoryWave("b", { tag: "plugin/w2", title: "Second" })])
    expect(screen.getByRole("group", { name: "plugin" })).toBeTruthy()
  })

  it("names an interrupted wave so, and a blocked one's reason", () => {
    expect(waveStageLabel({ stage: "building", reason: null, interrupted: true })).toBe("interrupted")
    expect(waveStageLabel({ stage: "blocked", reason: "gates", interrupted: false })).toBe("blocked · gates")
    expect(waveStageLabel({ stage: "blocked", reason: "rejected", interrupted: false })).toBe("blocked · rejected")
  })

  it("holds a wave's done tasks as cards, no pending specs, and closes from its header", () => {
    renderTree([factoryWave("a", { tag: "w1", title: "Wave one", counts: { total: 3, done: 1 } })], [factoryTask("t1", { title: "Task done", state: "done", wave: "a" })])
    const wave = within(screen.getByRole("group", { name: "Wave one" }))
    expect(wave.getByRole("button", { name: "Task done" })).toBeTruthy()
    expect(screen.queryByRole("list", { name: "Pending" })).toBeNull()

    fireEvent.click(header("Wave one"))
    expect(wave.queryByRole("button", { name: "Task done" })).toBeNull()
  })

  it("starts closed when asked", () => {
    renderTree([factoryWave("a", { tag: "w1", title: "Wave one", stage: "merged" })], [factoryTask("t1", { title: "Task done", state: "done", wave: "a" })], vi.fn(), false)
    expect(header("Wave one")).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByRole("button", { name: "Task done" })).toBeNull()
  })

  it("is a disclosure: its header controls the content below the meta", () => {
    renderTree([factoryWave("a", { tag: "w1", title: "Wave one", stage: "merged" })], [factoryTask("t1", { title: "Task done", state: "done", wave: "a" })])
    const title = header("Wave one")
    const content = document.getElementById(title.getAttribute("aria-controls") ?? "")
    expect(content).toContainElement(screen.getByRole("button", { name: "Task done" }))
    expect(content).not.toContainElement(screen.getByLabelText("Stage"))
  })

  it("reads nothing for a closed wave, and once opened shows its reviews, failed gates and merge from waves.get", async () => {
    renderTree([factoryWave("a", {
      tag: "w1", title: "Wave one", stage: "merged", reviews: [review()],
      gates: [{ at: "2026-01-01T02:00:00Z", phase: "merge", passed: false, wallMs: 2000, log: "1 test failed" }],
      merge: { at: "2026-01-01T03:00:00Z", from: "0123456789abcdef", to: "fedcba9876543210" },
    })], [], vi.fn(), false)
    await act(async () => {})
    expect(api.callFactory).not.toHaveBeenCalled()

    fireEvent.click(header("Wave one"))
    const outcome = await screen.findByRole("list", { name: "Outcome" })
    expect(api.callFactory.mock.calls).toEqual([["waves.get", { id: "a" }]])
    expect(outcome).toHaveTextContent("approved")
    expect(outcome).toHaveTextContent("1 test failed")
    expect(outcome).toHaveTextContent("01234567..fedcba98")
  })

  it("shows why a wave's details could not be read, below its title and stage", async () => {
    renderTree([factoryWave("a", { tag: "w1", title: "Wave one" })], [], vi.fn(), false)
    api.callFactory.mockRejectedValue(new Error("Factory is down"))
    fireEvent.click(header("Wave one"))
    expect(await screen.findByRole("alert")).toHaveTextContent("Factory is down")
    expect(screen.getByLabelText("Stage")).toBeTruthy()
  })

  it("shows a wave's reviews newest first: a rejected one with its findings open, an approved one", async () => {
    renderTree([factoryWave("a", { tag: "w1", reviews: [
      review({ round: 1, verdict: "rejected", agent: { tier: "big", model: "gpt-5", thinking: null }, findings: [
        { severity: "critical", file: "src/app.ts", line: 12, text: "Leaks the token" },
        { severity: "medium", file: "README.md", line: null, text: "Typo" },
      ] }),
      review({ round: 2, at: "2026-01-01T02:00:00Z" }),
    ] })])

    const rows = within(await screen.findByRole("list", { name: "Outcome" })).getAllByRole("listitem").filter((item) => item.textContent?.startsWith("review"))
    expect(rows).toHaveLength(2)
    expect(rows[0]).toHaveTextContent("claude-opus")
    expect(rows[0]).toHaveTextContent("1.2k in / 300 out · $0.05 · ")
    expect(rows[0]).toHaveTextContent("approved")
    expect(rows[1]).toHaveTextContent("gpt-5")
    expect(rows[1]).toHaveTextContent("rejected")
    expect(rows[1]).toHaveTextContent("2 findings")
    expect(rows[1]).toHaveTextContent("src/app.ts:12")
    expect(rows[1]).toHaveTextContent("critical")
    expect(rows[1]).toHaveTextContent("Leaks the token")
    expect(within(rows[1]).getByText("README.md")).toBeTruthy()
  })

  it("shows a review of an older factory release under today's severities, a former minor finding not as a rejecting one", async () => {
    const older = ["blocker", "major", "minor"].map((severity) => ({ severity, file: "src/app.ts", line: 1, text: `was ${severity}` }))
    renderTree([factoryWave("a", { tag: "w1", reviews: [review({ verdict: "rejected", findings: older as unknown as FactoryWaveReview["findings"] })] })])

    const outcome = within(await screen.findByRole("list", { name: "Outcome" }))
    for (const severity of ["critical", "high"]) expect(outcome.getByText(severity)).toHaveClass("text-diff-removed")
    expect(outcome.getByText("medium")).not.toHaveClass("text-diff-removed")
  })

  it("names a failed review by its status", async () => {
    renderTree([factoryWave("a", { tag: "w1", reviews: [review({ verdict: "failed", status: "timeout" })] })])
    expect(await screen.findByRole("list", { name: "Outcome" })).toHaveTextContent("timed out")
  })

  it("shows the merged commit range short in the outcome", async () => {
    renderTree([factoryWave("a", { tag: "w1", stage: "merged", merge: { at: "2026-01-01T03:00:00Z", from: "0123456789abcdef", to: "fedcba9876543210" } })])
    const outcome = await screen.findByRole("list", { name: "Outcome" })
    expect(within(outcome).getByLabelText("Merged range")).toHaveTextContent("01234567..fedcba98")
  })

  it("shows a failed gate run with its log, and no passed one", async () => {
    renderTree([factoryWave("a", { tag: "w1", gates: [
      { at: "2026-01-01T01:00:00Z", phase: "review", passed: true, wallMs: 1000, log: "all green" },
      { at: "2026-01-01T02:00:00Z", phase: "merge", passed: false, wallMs: 2000, log: "1 test failed" },
    ] })])
    const outcome = await screen.findByRole("list", { name: "Outcome" })
    expect(outcome).toHaveTextContent("merge gate")
    expect(outcome).toHaveTextContent("1 test failed")
    expect(outcome).not.toHaveTextContent("review gate")
    expect(outcome).not.toHaveTextContent("all green")
  })

  it("shows nothing of the outcome while only passed gates ran", async () => {
    renderTree([factoryWave("a", { tag: "w1", gates: [{ at: "2026-01-01T01:00:00Z", phase: "review", passed: true, wallMs: 1000, log: null }] })])
    await waitFor(() => expect(screen.queryByRole("status")).toBeNull())
    expect(screen.queryByRole("list", { name: "Outcome" })).toBeNull()
  })

  it("opens the supervisor's and the reviewer's Pi sessions by their ids", async () => {
    const onOpenSession = vi.fn<(sessionId: string) => void>()
    renderTree([factoryWave("a", { tag: "w1", title: "Board shows waves", origin: "supervisor-1", reviews: [review({ sessionId: "reviewer-1" })] })], [], onOpenSession)

    expect(screen.getByText("Board shows waves")).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Open supervisor session" }))
    fireEvent.click(await screen.findByRole("button", { name: "Open reviewer session" }))
    expect(onOpenSession.mock.calls).toEqual([["supervisor-1"], ["reviewer-1"]])
  })

  it("has no session links without the sessions' ids", async () => {
    renderTree([factoryWave("a", { tag: "w1", origin: null, reviews: [review({ sessionId: null })] })])
    await screen.findByRole("list", { name: "Outcome" })
    expect(screen.queryByRole("button", { name: "Open supervisor session" })).toBeNull()
    expect(screen.queryByRole("button", { name: "Open reviewer session" })).toBeNull()
  })
})

/** The tree as `path merged/total cost (wave ids)`, depth first. */
function outline(group: WaveGroup): string[] {
  return group.children.flatMap((child) => [
    `${child.path} ${child.counts.merged}/${child.counts.total} ${child.usage?.cost ?? "-"} (${child.waves.map((wave) => wave.id).join(",")})`,
    ...outline(child),
  ])
}

describe("treeOfWaves", () => {
  it("builds tracks and milestones from the waves' tag prefixes, each counting its waves, the merged ones and their usage", () => {
    const root = treeOfWaves([
      factoryWave("a", { tag: "plugin/m1/w1", stage: "merged", usage: { input: 10, output: 5, cacheRead: 0, cacheWrite: 0, cost: 1 } }),
      factoryWave("b", { tag: "plugin/m1/w2", usage: { input: 20, output: 5, cacheRead: 0, cacheWrite: 0, cost: 2 } }),
      factoryWave("c", { tag: "plugin/m2/w1", stage: "merged" }),
      factoryWave("d", { tag: "board/w1", usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 0.5 } }),
      factoryWave("e", { tag: "solo" }),
    ])

    expect(root.waves.map((wave) => wave.id)).toEqual(["e"])
    expect(outline(root)).toEqual([
      "board 0/1 0.5 (d)",
      "plugin 2/3 3 ()",
      "plugin/m1 1/2 3 (a,b)",
      "plugin/m2 1/1 - (c)",
    ])
    expect(root.children[1].usage).toEqual({ input: 30, output: 10, cacheRead: 0, cacheWrite: 0, cost: 3 })
  })

  it("carries cache reads and writes through the sum", () => {
    const root = treeOfWaves([
      factoryWave("a", { tag: "p/w1", usage: { input: 10, output: 5, cost: 1, cacheRead: 100, cacheWrite: 7 } }),
      factoryWave("b", { tag: "p/w2", usage: { input: 20, output: 5, cacheRead: 50, cacheWrite: 0, cost: 2 } }),
      factoryWave("c", { tag: "p/w3", usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, cost: 0 } }),
    ])
    expect(root.children[0].usage).toEqual({ input: 31, output: 11, cost: 3, cacheRead: 150, cacheWrite: 7 })
  })

  it("orders by name, numbers by value, whatever the listed order", () => {
    const waves = [factoryWave("ten", { tag: "p/w10" }), factoryWave("two", { tag: "p/w2" })]
    expect(treeOfWaves(waves).children[0].waves.map((wave) => wave.id)).toEqual(["two", "ten"])
    expect(treeOfWaves([...waves].reverse()).children[0].waves.map((wave) => wave.id)).toEqual(["two", "ten"])
  })
})

describe("waveColumn", () => {
  const column = (stage: FactoryWaveStage, hasDone = false, interrupted = false) => waveColumn({ stage, interrupted }, hasDone)

  it("puts a wave being built, reviewed or merged in Merging, a building one only once a task is done", () => {
    expect(column("building")).toBeNull()
    expect(column("building", true)).toBe("merging")
    expect(column("reviewing")).toBe("merging")
    expect(column("merging")).toBe("merging")
  })

  it("puts a wave resting on the supervisor or interrupted in Waiting, a merged or cancelled one in Finished", () => {
    expect(column("blocked")).toBe("waiting")
    expect(column("building", false, true)).toBe("waiting")
    expect(column("merged")).toBe("finished")
    expect(column("cancelled")).toBe("finished")
  })
})
