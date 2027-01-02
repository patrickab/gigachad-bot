// Tests of the declared factory reads: how long each rests, which views share one read, and what an agent's page asks.
import { describe, expect, it, vi } from "vitest"
import { factoryRead, FACTORY_VIEWS, type FactoryViewRead } from "@/lib/client"
import { revalidateStale } from "../resource"

const REPO = "/git/repo"

const callFactory = vi.hoisted(() => vi.fn())
vi.mock("../../api", async (importOriginal) => ({ ...await importOriginal<object>(), callFactory }))

type DeclareRead = (scope: never) => FactoryViewRead
const DECLARED_READS = Object.entries<Record<string, DeclareRead>>(FACTORY_VIEWS).flatMap(([view, reads]) =>
  Object.entries(reads).map(([name, declare]) => [`${view}.${name}`, declare] as const))

/** Never called: the type check alone proves that a read built outside the table is refused. */
export function readOutsideTheTable() {
  // @ts-expect-error a free action and params are no declared read
  factoryRead({ action: "tasks.list", params: { repo: REPO }, restMs: 10_000 })
}

describe("FACTORY_VIEWS", () => {
  it.each(DECLARED_READS)("rests %s at least 10 s", (_name, declare) => {
    expect(declare(REPO as never).restMs).toBeGreaterThanOrEqual(10_000)
  })

  it("asks for the whole history of an agent page's scope", () => {
    expect(FACTORY_VIEWS.agentWindow.waves({ id: "wave1" })).toMatchObject({ action: "waves.list", params: { id: "wave1", all: true } })
  })

  it("gives views of the same scope the same shared read", () => {
    expect(factoryRead(FACTORY_VIEWS.plansPanel.fastLaneTasks(REPO))).toBe(factoryRead(FACTORY_VIEWS.board.tasks(REPO)))
    expect(factoryRead(FACTORY_VIEWS.olderTasks.tasks(REPO))).not.toBe(factoryRead(FACTORY_VIEWS.board.tasks(REPO)))
    expect(factoryRead(FACTORY_VIEWS.board.tasks("/git/other"))).not.toBe(factoryRead(FACTORY_VIEWS.board.tasks(REPO)))
  })
})

describe("factoryRead", () => {
  it("leaves a failed first read to its own refresh, shown or not", async () => {
    callFactory.mockRejectedValue(new Error("down"))
    const hidden = factoryRead(FACTORY_VIEWS.board.tasks("/git/hidden"))
    const shown = factoryRead(FACTORY_VIEWS.board.tasks("/git/shown"))
    const stopShowing = shown.show(0)
    await Promise.all([hidden.refresh(), shown.refresh()])
    callFactory.mockClear()

    revalidateStale()

    expect(callFactory).not.toHaveBeenCalled()
    stopShowing()
  })
})
