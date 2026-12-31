// When a session opens on its overview, what waits at the end of its chat, and what picking or rejecting does to the composer's draft.
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { frontTab, showStage } from "@/components/ui/snap-view/content"
import { openViews } from "@/components/ui/snap-view/openViews"
import { enterMode, isModeOpen } from "@/components/ui/snap-view/sidebarTools"
import { stagedChips } from "@/features/conversation/composer/composerChips"
import { composerDraftText, forgetComposerDraft, updateComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { resetResources } from "@/lib/client"
import type { Briefing, SessionDecision, SessionLogEntry } from "@/lib/domain/threads"
import { piDraftKey } from "../composerInput"
import { factoryItemView, factoryView } from "../factory/snapFactoryView"
import { SessionOverview, WaitingInChat } from "../session-page/SessionOverview"
import { leaveOverview, shownOverviews } from "../session-page/shownOverviews"
import { useOverviewOnEntry } from "../session-page/useOverviewOnEntry"

const REPORT: Briefing = { at: "2026-01-02T10:00:00Z", status: "Built", answeredAt: null, openDecisions: 2 }
const SEEN: Briefing = { ...REPORT, answeredAt: "2026-01-02T11:00:00Z" }
const DECISION: SessionDecision = { code: "D1", question: "Ship it?", background: "Tests pass.", options: ["Now", "Next week"], recommendation: "", about: "", askedAt: REPORT.at, answer: "", answeredAt: null, topic: "" }
const BRAINSTORM = { repo: "/repo", store: "/repo" }
const world = vi.hoisted(() => ({ briefings: {} as Record<string, unknown>, status: {} as object, areRowsLoading: false, isTabActive: true, logReads: 0, tab: null as object | null, entries: [] as object[], rejected: [] as string[], isRefused: false }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<object>(), useTabActive: () => world.isTabActive, useTabValue: () => world.tab }))
vi.mock("@/lib/client/api/threads", async (importOriginal) => ({ ...await importOriginal<object>(), fetchBriefings: () => Promise.resolve(world.briefings) }))
vi.mock("@/features/threads/threadSessions", () => ({ useSessionRows: () => ({ rows: [], loading: world.areRowsLoading }), useThreadSessionStatus: () => ({ waiting: false, failed: false, ...world.status }) }))
vi.mock("@/lib/client", async (importOriginal) => ({ 
  ...await importOriginal<object>(),
  fetchSessionLog: () => { world.logReads += 1; return Promise.resolve({ entries: world.entries, decisions: [DECISION], topics: [] }) },
  rejectDecision: (_threadId: string, { code }: { code: string }) => {
    if (world.isRefused) return Promise.reject(new Error("Offline"))
    world.rejected.push(code)
    return Promise.resolve()
  },
}))

const isOverviewShown = () => shownOverviews.get().t1 === true
async function enterThread() {
  const { rerender } = renderHook((isSearching: boolean) => useOverviewOnEntry("t1", isSearching), { initialProps: false })
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  return rerender
}
const renderWaiting = () => render(<WaitingInChat threadId="t1" brainstormRef={BRAINSTORM} sentCount={0} />)

beforeEach(() => vi.useFakeTimers())

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  resetResources()
  forgetComposerDraft(piDraftKey("t1"))
  Object.assign(world, { briefings: {}, status: {}, areRowsLoading: false, isTabActive: true, logReads: 0, tab: null, entries: [], rejected: [], isRefused: false })
})

const SESSION_TAB = { tab: { id: "tab", workspaceItem: { id: "pi", kind: "pi", pi: { repo: "/repo", threadId: "t1" } } } }

it.each([
  ["seen reports too", { briefings: { t1: SEEN } }, true],
  ["a failed turn too", { briefings: { t1: REPORT }, status: { failed: true } }, true],
  ["a session without a report shows its chat", { briefings: {} }, false],
])("entering a session with a report opens its overview: %s", async (_case, given, isShown) => {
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

it("the overview reads the log once for its news and its history", async () => {
  render(<SessionOverview threadId="t1" brainstormRef={BRAINSTORM} column={null} paddingBottom={0} />)
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  expect(world.logReads).toBe(1)
})

it("the overview names a failed turn", () => {
  Object.assign(world, { status: { failed: true } })
  render(<SessionOverview threadId="t1" brainstormRef={BRAINSTORM} column={null} paddingBottom={0} />)
  expect(screen.getByText("The last turn failed")).toBeTruthy()
})

it("a picked option waits in the composer, another one replaces it, and picked again it is gone", async () => {
  vi.useRealTimers()
  world.briefings = { t1: SEEN }
  renderWaiting()
  const now = await waitFor(() => screen.getByRole("button", { name: /Now/ }))
  const labels = () => stagedChips(piDraftKey("t1")).map(({ label }) => label)
  expect(labels()).toEqual([])
  fireEvent.click(now)
  fireEvent.click(screen.getByRole("button", { name: /Next week/ }))
  expect(labels()).toEqual(["D1 · O2"])
  fireEvent.click(screen.getByRole("button", { name: /Next week/ }))
  expect(labels()).toEqual([])
})

it("selecting an option's text does not pick it, a key does", async () => {
  vi.useRealTimers()
  world.briefings = { t1: SEEN }
  renderWaiting()
  const now = await waitFor(() => screen.getByRole("button", { name: /Now/ }))
  window.getSelection()?.selectAllChildren(now)
  fireEvent.click(now)
  expect(stagedChips(piDraftKey("t1"))).toEqual([])
  window.getSelection()?.removeAllRanges()
  fireEvent.keyDown(now, { key: "Enter" })
  expect(stagedChips(piDraftKey("t1"))).toHaveLength(1)
})

it("a picked option replaces the answer that a message taken back left in the draft", async () => {
  vi.useRealTimers()
  updateComposerDraft(piDraftKey("t1"), () => "And hurry\n\nD1 Ship it? → O1 Now")
  world.briefings = { t1: SEEN }
  renderWaiting()
  fireEvent.click(await waitFor(() => screen.getByRole("button", { name: /Next week/ })))
  expect(composerDraftText(piDraftKey("t1"))).toBe("And hurry\n\nD1 Ship it? → O2 Next week")
})

it("news from while the user was elsewhere waits at the end of the chat with the decisions, a later report does not", async () => {
  vi.setSystemTime("2026-01-02T12:00:00Z")
  const report = (at: string, status: string): SessionLogEntry => ({ at, status, done: "", answeredAt: null, topic: "" })
  Object.assign(world, { briefings: { t1: REPORT }, entries: [report("2026-01-02T12:00:05Z", "Built while watching"), report(REPORT.at, "Built while away")] })
  renderWaiting()
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  expect(screen.getByText("Built while away")).toBeTruthy()
  expect(screen.getByRole("article", { name: "D1 Ship it?" })).toBeTruthy()
  expect(screen.queryByText("Built while watching")).toBeNull()
})

it("a rejected decision goes with its picked answer", async () => {
  vi.useRealTimers()
  world.briefings = { t1: SEEN }
  renderWaiting()
  fireEvent.click(await waitFor(() => screen.getByRole("button", { name: /Now/ })))
  fireEvent.click(screen.getByRole("button", { name: "Reject D1" }))
  await waitFor(() => expect(stagedChips(piDraftKey("t1"))).toEqual([]))
  expect(world.rejected).toEqual(["D1"])
  expect(screen.queryByRole("article")).toBeNull()
})

it("a rejected decision goes with an answer that stands in the draft as text", async () => {
  vi.useRealTimers()
  world.briefings = { t1: SEEN }
  updateComposerDraft(piDraftKey("t1"), () => "And hurry\n\nD1 Ship it? → O1 Now")
  renderWaiting()
  fireEvent.click(await waitFor(() => screen.getByRole("button", { name: "Reject D1" })))
  await waitFor(() => expect(composerDraftText(piDraftKey("t1"))).toBe("And hurry"))
})

it("rejecting the last open decision takes the whole card away, before the log is read again", async () => {
  vi.useRealTimers()
  render(<SessionOverview threadId="t1" brainstormRef={BRAINSTORM} column={null} paddingBottom={0} />)
  const card = await screen.findByRole("region", { name: "Decisions" })
  fireEvent.click(screen.getByRole("button", { name: "Reject D1" }))
  expect(card.isConnected).toBe(false)
})

it("a refused rejection brings the decision back with the reason", async () => {
  vi.useRealTimers()
  Object.assign(world, { briefings: { t1: SEEN }, isRefused: true })
  renderWaiting()
  fireEvent.click(await waitFor(() => screen.getByRole("button", { name: "Reject D1" })))
  expect(await screen.findByText("Offline")).toBeTruthy()
  expect(screen.getByRole("article")).toBeTruthy()
})

it("what waits is not read while its tab is in the background", async () => {
  world.briefings = { t1: SEEN }
  const { rerender } = renderWaiting()
  await act(async () => { await vi.advanceTimersByTimeAsync(3_000) })
  world.isTabActive = false
  rerender(<WaitingInChat threadId="t1" brainstormRef={BRAINSTORM} sentCount={0} />)
  const readsBefore = world.logReads
  await act(async () => { await vi.advanceTimersByTimeAsync(30_000) })
  expect(readsBefore).toBeGreaterThan(1)
  expect(world.logReads).toBe(readsBefore)
})
