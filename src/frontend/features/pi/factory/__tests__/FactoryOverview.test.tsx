// The overview times its opening: started before the plans report themselves drawn, and only while it is on screen.
import { cleanup, render } from "@testing-library/react"
import { useEffect } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"

const calls = vi.hoisted(() => [] as string[])
vi.mock("@/lib/perf", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/perf")>(),
  startInteraction: (name: string) => calls.push(`start ${name}`),
  cancelInteraction: (name: string) => calls.push(`cancel ${name}`),
}))
vi.mock("@/features/factory/panel/FactorySidebar", () => ({
  FactorySidebar: function Plans({ isShown }: { isShown: boolean }) {
    useEffect(() => { if (isShown) calls.push("drawn") }, [isShown])
    return null
  },
}))

import { frontThread } from "../../frontThread"
import { FactoryOverview } from "../FactoryOverview"

const overview = (isShown: boolean) => <FactoryOverview isShown={isShown} revealDecisionId={null} onRevealed={() => {}} />

beforeEach(() => {
  calls.length = 0
  frontThread.set({ threadId: null, repo: "/git/a" } as NonNullable<ReturnType<typeof frontThread.get>>)
})
afterEach(() => {
  cleanup()
  frontThread.set(null)
})

it("starts timing before cached plans are drawn, and drops it once hidden", () => {
  const { rerender } = render(overview(true))
  expect(calls).toEqual(["start open_plans", "drawn"])
  rerender(overview(false))
  expect(calls.at(-1)).toBe("cancel open_plans")
})

it("times nothing in a collapsed sidebar until it is opened", () => {
  const { rerender } = render(overview(false))
  expect(calls).toEqual([])
  rerender(overview(true))
  expect(calls).toEqual(["start open_plans", "drawn"])
})
