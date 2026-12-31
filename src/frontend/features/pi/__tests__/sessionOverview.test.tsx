// When a session opens on its overview, and what that shows.
import { act, cleanup, fireEvent, render, renderHook, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { rightPanel } from "@/components/ui/center"
import { frontTab, showStage } from "@/components/ui/snap-view/content"
import { openViews } from "@/components/ui/snap-view/openViews"
import { enterMode, isModeOpen } from "@/components/ui/snap-view/sidebarTools"
import { resetResources } from "@/lib/client"
import type { Briefing, SessionDecision } from "@/lib/domain/threads"
import { factoryItemView, factoryView } from "../factory/snapFactoryView"
import { SessionOverview } from "../session-page/SessionOverview"
import { leaveOverview, shownOverviews } from "../session-page/shownOverviews"
import { useOverviewOnEntry } from "../session-page/useOverviewOnEntry"

const REPORT: Briefing = { at: "2026-01-02T10:00:00Z", status: "Built", answeredAt: null, openDecisions: 2 }
const SEEN: Briefing = { ...REPORT, answeredAt: "2026-01-02T11:00:00Z" }
const SETTLED: Briefing = { ...SEEN, openDecisions: 0 }
const DECISION: SessionDecision = { code: "D1", question: "Ship it?", background: "Tests pass.", options: ["Now", "Next week"], recommendation: "", about: "", askedAt: REPORT.at, answer: "", answeredAt: null, topic: "" }
const BRAINSTORM = { repo: "/repo", store: "/repo" }
const world = vi.hoisted(() => ({ briefings: {} as Record<string, unknown>, status: {} as object, areRowsLoading: false, isTabActive: true, logReads: 0, tab: null as object | null, entries: [] as object[] }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<object>(), useTabActive: () => world.isTabActive, useTabValue: () => world.tab }))
vi.mock("@/lib/client/api/threads", async (importOriginal) => ({ ...await importOriginal<object>(), fetchBriefings: () => Promise.resolve(world.briefings) }))
vi.mock("@/features/threads/threadSessions", () => ({ useSessionRows: () => ({ rows: [], loading: world.areRowsLoading }), useThreadSessionStatus: () => ({ waiting: false, failed: false, ...world.status }) }))
vi.mock("@/lib/client", async (importOriginal) => ({ 
  ...await importOriginal<object>(),
  fetchSessionLog: () => { world.logReads += 1; return Promise.resolve({ entries: world.entries, decisions: [DECISION], topics: [] }) },
}))

const isOverviewShown = () => shownOverviews.get().t1 === true
async function enterThread() {
  const { rerender } = renderHook((isSearching: boolean) => useOverviewOnEntry("t1", isSearching), { initialProps: false })
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  return rerender
}
const focusComposer = vi.fn()
const showSessionOverview = async () => {
  render(<SessionOverview threadId="t1" brainstormRef={BRAINSTORM} column={null} paddingBottom={0} focusComposer={focusComposer} />)
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
}

beforeEach(() => vi.useFakeTimers())

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  resetResources()
  Object.assign(world, { briefings: {}, status: {}, areRowsLoading: false, isTabActive: true, logReads: 0, tab: null, entries: [] })
})

const SESSION_TAB = { tab: { id: "tab", workspaceItem: { id: "pi", kind: "pi", pi: { repo: "/repo", threadId: "t1" } } } }

it.each([
  ["open decisions of seen reports", { briefings: { t1: SEEN } }, true],
  ["news without a decision", { briefings: { t1: { ...REPORT, openDecisions: 0 } } }, true],
  ["not once all is seen and answered", { briefings: { t1: SETTLED } }, false],
  ["a failed turn too", { briefings: { t1: REPORT }, status: { failed: true } }, true],
  ["a session without a report shows its chat", { briefings: {} }, false],
])("entering a session where something waits opens its overview: %s", async (_case, given, isShown) => {
  Object.assign(world, { tab: SESSION_TAB, ...given })
  await enterThread()
  expect(isOverviewShown()).toBe(isShown)
})

it("a search hit shows the chat instead of the overview", async () => {
  Object.assign(world, { tab: SESSION_TAB, briefings: { t1: REPORT } })
  const rerender = await enterThread()
  rerender(true)
  expect(isOverviewShown()).toBe(false)
})

it("a chat beside a file opens on the chat", async () => {
  world.briefings = { t1: REPORT }
  await enterThread()
  expect(isOverviewShown()).toBe(false)
})

it("a first report that arrives while the user chats does not cover the chat", async () => {
  world.tab = SESSION_TAB
  await enterThread()
  world.briefings = { t1: REPORT }
  await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
  expect(isOverviewShown()).toBe(false)
})

it("a tab that comes back to the front opens on its overview again", async () => {
  Object.assign(world, { tab: SESSION_TAB, briefings: { t1: REPORT } })
  const rerender = await enterThread()
  act(() => { leaveOverview("t1") })
  world.isTabActive = false
  rerender(false)
  world.isTabActive = true
  rerender(false)
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  expect(isOverviewShown()).toBe(true)
})

it("Escape leads from the overview to the chat alone, also out of the factory left open in the tab", async () => {
  Object.assign(world, { tab: SESSION_TAB, briefings: { t1: REPORT } })
  await enterThread()
  frontTab.set("tab")
  act(() => enterMode(factoryView))
  act(() => { fireEvent.keyDown(document.body, { key: "Escape" }) })
  expect([isOverviewShown(), isModeOpen()]).toEqual([false, false])
  frontTab.set(null)
})

it("Enter leads from the overview to the chat with its work beside it, but presses a focused button", async () => {
  Object.assign(world, { tab: SESSION_TAB, briefings: { t1: REPORT } })
  await enterThread()
  frontTab.set("tab")
  render(<button type="button">Details</button>)
  fireEvent.keyDown(screen.getByRole("button", { name: "Details" }), { key: "Enter" })
  expect(isOverviewShown()).toBe(true)
  act(() => { fireEvent.keyDown(document.body, { key: "Enter" }) })
  expect([isOverviewShown(), openViews.get().map(({ kind, dockedIn }) => [kind, dockedIn])]).toEqual([false, [["session-work", "tab"]]])
  frontTab.set(null)
})

it("Escape also puts away a side panel that was opened from the overview without a mode", async () => {
  Object.assign(world, { tab: SESSION_TAB, briefings: { t1: REPORT } })
  const collapse = vi.fn()
  rightPanel.set({ isCovering: false, setCovering: () => {}, isOwnerShown: false, isCentered: false, isBarless: false, collapse })
  await enterThread()
  act(() => { fireEvent.keyDown(document.body, { key: "Escape" }) })
  expect([isOverviewShown(), collapse.mock.calls.length]).toEqual([false, 1])
  rightPanel.set(null)
})

it("Escape closes a graph over the overview first, then leads to the chat alone", async () => {
  Object.assign(world, { tab: SESSION_TAB, briefings: { t1: REPORT } })
  frontTab.set("tab")
  await enterThread()
  act(() => { enterMode(factoryView); showStage(factoryItemView, { path: "", title: "All plans" }) })

  fireEvent.keyDown(document.body, { key: "Escape" })
  expect([openViews.get().some((view) => view.isStage), isModeOpen(), isOverviewShown()]).toEqual([false, true, true])
  fireEvent.keyDown(document.body, { key: "Escape" })
  expect([isModeOpen(), isOverviewShown()]).toEqual([false, false])
  frontTab.set(null)
})

it("the chat is back for good once nothing waits any more", async () => {
  Object.assign(world, { tab: SESSION_TAB, briefings: { t1: REPORT } })
  await enterThread()
  world.briefings = { t1: SETTLED }
  await act(async () => { await vi.advanceTimersByTimeAsync(60_000) })
  expect(isOverviewShown()).toBe(false)
  world.briefings = { t1: REPORT }
  await act(async () => { await vi.advanceTimersByTimeAsync(60_000) })
  expect(isOverviewShown()).toBe(false)
})

it("the overview shows only what waits, without the history and the side panel", async () => {
  const report = (status: string, answeredAt: string | null) => ({ at: REPORT.at, status, done: "", answeredAt, topic: "" })
  world.entries = [report("Unread", null), report("Read", SEEN.answeredAt)]
  const collapse = vi.fn()
  rightPanel.set({ isCovering: false, setCovering: () => {}, isOwnerShown: false, isCentered: false, isBarless: false, collapse })
  await showSessionOverview()
  expect(screen.getByRole("article", { name: "D1 Ship it?" })).toBeTruthy()
  expect(screen.getByText("Unread")).toBeTruthy()
  expect(screen.queryByRole("button", { name: "1 report" })).toBeNull()
  expect(collapse).toHaveBeenCalledOnce()
  rightPanel.set(null)
})

it("the overview names a failed turn", async () => {
  Object.assign(world, { status: { failed: true } })
  await showSessionOverview()
  expect(screen.getByText("The last turn failed")).toBeTruthy()
})

it("text of a decision stays selected for copying when the mouse is released", async () => {
  focusComposer.mockClear()
  await showSessionOverview()
  const decision = screen.getByRole("button", { name: /Ship it\?/, expanded: false })
  decision.focus()
  window.getSelection()?.selectAllChildren(decision)
  fireEvent.click(decision, { detail: 1 })
  expect(focusComposer).not.toHaveBeenCalled()
  // Enter must not press the decision
  expect(document.activeElement).toBe(document.body)
  window.getSelection()?.removeAllRanges()
})

it("a click on what is open leaves Enter to the composer, a key press on it does not", async () => {
  focusComposer.mockClear()
  await showSessionOverview()
  const decision = screen.getByRole("button", { name: /Ship it\?/, expanded: false })
  fireEvent.keyDown(decision, { key: "Enter" })
  fireEvent.click(screen.getByText("Open for you"), { detail: 1 })
  expect(focusComposer).not.toHaveBeenCalled()
  decision.focus()
  fireEvent.click(decision, { detail: 1 })
  expect(focusComposer).toHaveBeenCalledOnce()
  // The composer takes no focus before the chat is loaded, and Enter must not press the decision again
  expect(document.activeElement).toBe(document.body)
})
