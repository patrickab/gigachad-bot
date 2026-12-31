// The page beside the factory's sidebar shows the plan graph and the analytics, also without a plan or a started chat.
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"

vi.mock("../../useThreadWork", () => ({
  useThreadWork: () => ({ origin: "t1", otherOwnIds: [], waves: [], brainstorm: null, activeAgents: [], cost: null, isRead: true, error: null }),
}))
vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<object>(),
  callFactory: () => new Promise(() => {}),
}))
vi.mock("@/features/threads/sessionCheckouts", () => ({ usePiRepositories: () => [], piSessionRepository: () => undefined, piSessionFolder: ({ cwd }: { cwd: string }) => cwd }))
vi.mock("@/features/factory/panel/FactoryGraphPage", () => ({
  FactoryGraphPage: ({ brainstormRef, viewSwitch }: { brainstormRef: { repo: string }; viewSwitch: React.ReactNode }) => <>{viewSwitch}<p>graph of {brainstormRef.repo}</p></>,
}))
vi.mock("@/features/factory/panel/WaveAnalytics", () => ({ WaveAnalytics: () => <p>figures of the waves</p> }))

import { closeView, openViews } from "@/components/ui/snap-view/openViews"
import { toggleMode } from "@/components/ui/snap-view/sidebarTools"
import { frontThread, type FrontThread } from "../../frontThread"
import { FactoryPage } from "../FactoryPage"
import { factoryView } from "../snapFactoryView"

const putInFront = (threadId: string | null) => frontThread.set({ tabId: "tab", threadId, repo: "/git/a", isFactorySession: null, insert: () => {}, openFile: () => {} } satisfies FrontThread)

beforeEach(() => toggleMode(factoryView))

afterEach(() => {
  cleanup()
  openViews.get().forEach(({ id }) => closeView(id))
  frontThread.set(null)
})

it.each([["a session without a plan", "t1"], ["a chat not started yet", null]])("shows %s the graph of its repository and the analytics", async (_case, threadId) => {
  putInFront(threadId)
  render(<FactoryPage isShown />)
  expect(screen.getByText("graph of /git/a")).toBeTruthy()
  fireEvent.click(screen.getByRole("button", { name: "Analytics" }))
  expect(await screen.findByText("figures of the waves")).toBeTruthy()
})

it("draws the plans of the project the factory was opened for, not those of the session in front", () => {
  putInFront("t1")
  toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
  render(<FactoryPage isShown />)
  expect(screen.getByText("graph of /git/b")).toBeTruthy()
})
