// The overview times its opening: started before the plans report themselves drawn, and only while it is on screen.
// A session gets its own plans at first and never those of others, a project all of them.
import { cleanup, render, screen } from "@testing-library/react"
import { useEffect, useState, type ReactNode } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"

const calls = vi.hoisted(() => [] as string[])
vi.mock("@/lib/perf", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/perf")>(),
  startInteraction: (name: string) => calls.push(`start ${name}`),
  cancelInteraction: (name: string) => calls.push(`cancel ${name}`),
}))
vi.mock("@/features/factory/panel/FactorySidebar", () => ({
  FactorySidebar: function Plans({ isShown, planHere, firstScope }: { isShown: boolean; planHere?: ReactNode; firstScope?: string }) {
    const [scope] = useState(firstScope)
    useEffect(() => { if (isShown) calls.push("drawn") }, [isShown])
    return <>{scope}{planHere}</>
  },
}))

const work = vi.hoisted(() => ({ isFactorySession: null as boolean | null }))
vi.mock("../../useThreadWork", () => ({
  useThreadWork: () => ({ origin: "t", otherOwnIds: [], waves: [], brainstorm: null, isRead: work.isFactorySession !== null, error: null, refresh: () => {}, ...work }),
}))

import { frontTab } from "@/components/ui/snap-view/content"
import { frontThread } from "../../frontThread"
import { FactoryOverview } from "../FactoryOverview"

const overview = (isShown: boolean, projectRepo: string | null = "/git/a") => <FactoryOverview projectRepo={projectRepo} isShown={isShown} revealDecisionId={null} onRevealed={() => {}} />

beforeEach(() => {
  calls.length = 0
  frontTab.set("tab-a")
  frontThread.set({ tabId: "tab-a", threadId: null, repo: "/git/a" } as NonNullable<ReturnType<typeof frontThread.get>>)
})
afterEach(() => {
  cleanup()
  frontTab.set(null)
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

const showThread = (isFactorySession: boolean | null, repo: string | null) => {
  work.isFactorySession = isFactorySession
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  render(overview(true, repo))
}

it.each([
  ["its own plans of a factory session", true, null, "local"],
  ["all plans of a project, also beside a factory session", true, "/git/a", "global"],
] as const)("opens on %s", (_case, isFactorySession, repo, scope) => {
  showThread(isFactorySession, repo)
  expect(screen.getByText(scope)).toBeTruthy()
})

it("turns to the session's own plans once it is no longer the project's", () => {
  work.isFactorySession = true
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  const { rerender } = render(overview(true, "/git/a"))
  rerender(overview(true, null))
  expect(screen.getByText("local")).toBeTruthy()
})

it.each([["not known yet", null], ["without factory work", false]])("shows no plans of others for a session %s", (_case, isFactorySession) => {
  showThread(isFactorySession, null)
  expect(calls).not.toContain("drawn")
})

it("offers a session without factory work to plan from the factory of its project", () => {
  showThread(false, "/git/a")
  expect(screen.getByText("Plan in this chat")).toBeTruthy()
})
