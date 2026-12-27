// Tests of the declared factory reads: what each asks of the factory, how long it rests and which views share one read.
import { afterEach, describe, expect, it, vi } from "vitest"

const api = vi.hoisted(() => ({ callFactory: vi.fn<(action: string, params: Record<string, unknown>) => Promise<unknown>>() }))

vi.mock("@/lib/client/api", () => api)

import { factoryRead, FACTORY_VIEWS, type FactoryViewRead } from "@/lib/client"

const REPO = "/git/repo"
const SESSION_PARTS = ["waveRows", "activeAgents", "cost", "brainstormRef"]

const DECLARED_READS: [string, FactoryViewRead, string, Record<string, unknown>][] = [
  ["board.tasks", FACTORY_VIEWS.board.tasks(REPO), "tasks.list", { repo: REPO, rows: true }],
  ["board.waves", FACTORY_VIEWS.board.waves(REPO), "waves.list", { repo: REPO, parts: ["waveRows"] }],
  ["board.wholeWaves", FACTORY_VIEWS.board.wholeWaves(REPO), "waves.list", { repo: REPO, parts: ["waves"] }],
  ["olderTasks.tasks", FACTORY_VIEWS.olderTasks.tasks(REPO), "tasks.list", { repo: REPO, all: true, rows: true }],
  ["plansPanel.brainstorm", FACTORY_VIEWS.plansPanel.brainstorm(REPO), "brainstorm.get", { repo: REPO, foldEnded: true }],
  ["plansPanel.fastLaneTasks", FACTORY_VIEWS.plansPanel.fastLaneTasks(REPO), "tasks.list", { repo: REPO, rows: true }],
  ["sessionWork.waves", FACTORY_VIEWS.sessionWork.waves("session1"), "waves.list", { origin: "session1", parts: SESSION_PARTS }],
  ["inbox.waves", FACTORY_VIEWS.inbox.waves(), "waves.list", { parts: ["waveRows"] }],
  ["releaseIndicator.status", FACTORY_VIEWS.releaseIndicator.status(REPO), "release.status", { repo: REPO }],
  ["agentWindow.waves", FACTORY_VIEWS.agentWindow.waves({ id: "wave1" }), "waves.list", { id: "wave1", all: true }],
]

/** Never called: the type check alone proves that a read built outside the table is refused. */
export function readOutsideTheTable() {
  // @ts-expect-error a free action and params are no declared read
  factoryRead({ action: "tasks.list", params: { repo: REPO }, restMs: 10_000 })
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("FACTORY_VIEWS", () => {
  it("has every declared read among the cases below", () => {
    const declared = Object.entries(FACTORY_VIEWS).flatMap(([view, reads]) => Object.keys(reads).map((name) => `${view}.${name}`))
    expect(DECLARED_READS.map(([name]) => name)).toEqual(declared)
  })

  it.each(DECLARED_READS)("asks the factory for exactly what %s declares", async (_name, declared, action, params) => {
    api.callFactory.mockReset().mockRejectedValue(new Error("no answer needed"))
    await factoryRead(declared).refresh()
    expect(api.callFactory.mock.calls).toEqual([[action, params]])
  })

  it.each(DECLARED_READS)("rests %s at least 10 s", (_name, declared) => {
    expect(declared.restMs).toBeGreaterThanOrEqual(10_000)
  })

  it("gives views of the same scope the same shared read", () => {
    expect(factoryRead(FACTORY_VIEWS.plansPanel.fastLaneTasks(REPO))).toBe(factoryRead(FACTORY_VIEWS.board.tasks(REPO)))
    expect(factoryRead(FACTORY_VIEWS.olderTasks.tasks(REPO))).not.toBe(factoryRead(FACTORY_VIEWS.board.tasks(REPO)))
    expect(factoryRead(FACTORY_VIEWS.board.tasks("/git/other"))).not.toBe(factoryRead(FACTORY_VIEWS.board.tasks(REPO)))
  })
})
