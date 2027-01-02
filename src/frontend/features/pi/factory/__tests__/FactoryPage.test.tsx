// The graph beside a session's own plans never draws those of others.
import { render, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"

vi.mock("@/features/factory/panel/FactoryGraphPage", () => ({ FactoryGraphPage: () => "graph" }))
const work = vi.hoisted(() => ({ isFactorySession: null as boolean | null }))
vi.mock("@/features/threads/useThreadWork", () => ({ useThreadWork: () => ({ origin: "t", otherOwnIds: [], brainstorm: null, ...work }) }))

import { frontThread } from "../../frontThread"
import { FactoryPage } from "../FactoryPage"

it.each([["not known yet", null, false], ["without factory work", false, false], ["with plans", true, true]])("for a session %s", (_case, isFactorySession, hasGraph) => {
  work.isFactorySession = isFactorySession
  frontThread.set({ tabId: "tab-a", threadId: "t", repo: "/git/a", isFactorySession } as NonNullable<ReturnType<typeof frontThread.get>>)
  render(<FactoryPage isShown />)
  expect(screen.queryByText("graph") !== null).toBe(hasGraph)
})
