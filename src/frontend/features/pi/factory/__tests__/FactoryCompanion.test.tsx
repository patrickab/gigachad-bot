// The page beside the factory's sidebar leads to the plan graph and the analytics, also without a plan or a started chat.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"

vi.mock("../../useThreadWork", () => ({
  useThreadWork: () => ({ origin: "t1", otherOwnIds: [], waves: [], brainstorm: null, activeAgents: [], cost: null, isRead: true, error: null }),
}))
vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<object>(),
  fetchSessionLog: () => new Promise(() => {}),
  fetchThreadUsage: () => new Promise(() => {}),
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
import { FactoryCompanion } from "../FactoryCompanion"
import { factoryView } from "../snapFactoryView"

const putInFront = (threadId: string | null) => frontThread.set({ tabId: "tab", threadId, repo: "/git/a", isFactorySession: null, insert: () => {}, openFile: () => {} } satisfies FrontThread)
const pick = (name: string) => fireEvent.click(screen.getByRole("button", { name }))

const closeAll = () => openViews.get().forEach(({ id }) => closeView(id))

beforeEach(() => toggleMode(factoryView))

afterEach(() => {
  cleanup()
  closeAll()
  frontThread.set(null)
})

it("shows a session without a plan the graph of its repository and the analytics, also while its log loads", async () => {
  putInFront("t1")
  render(<FactoryCompanion isShown />)
  await screen.findByRole("button", { name: "Work", pressed: true })
  pick("Graph")
  expect(screen.getByText("graph of /git/a")).toBeTruthy()
  // The log stays mounted but hidden, with a switch of its own
  fireEvent.click(screen.getAllByRole("button", { name: "Analytics" }).at(-1)!)
  expect(await screen.findByText("figures of the waves")).toBeTruthy()
})

it("starts a chat not started yet with the graph, and shows its work once it started", async () => {
  putInFront(null)
  render(<FactoryCompanion isShown />)
  expect(screen.getByText("graph of /git/a")).toBeTruthy()
  expect(screen.queryByRole("button", { name: "Work" })).toBeNull()
  act(() => putInFront("t1"))
  expect(await screen.findByRole("button", { name: "Work", pressed: true })).toBeTruthy()
  expect(screen.queryByText("graph of /git/a")).toBeNull()
})

it("draws the plans of the project the factory was opened for, not those of the session in front", async () => {
  putInFront("t1")
  toggleMode(factoryView, { repo: "/git/b", isOfRepo: true })
  render(<FactoryCompanion isShown />)
  await screen.findByRole("button", { name: "Work", pressed: true })
  pick("Graph")
  expect(screen.getByText("graph of /git/b")).toBeTruthy()
})

it("is the session's work alone once the factory is closed", async () => {
  putInFront("t1")
  render(<FactoryCompanion isShown />)
  await screen.findByRole("button", { name: "Analytics" })
  act(closeAll)
  expect(await screen.findByLabelText("Loading the log")).toBeTruthy()
  expect(screen.queryByRole("button", { name: "Analytics" })).toBeNull()
})
