// When the briefing on a thread's composer unfolds, and what picking an option does to the composer's draft.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { stagedChips } from "@/features/conversation/composer/composerChips"
import { composerDraftText, forgetComposerDraft, updateComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { resetResources } from "@/lib/client"
import type { Briefing, SessionDecision } from "@/lib/domain/threads"
import { piDraftKey } from "../composerInput"
import { BriefingPanel } from "../session-page/BriefingPanel"
import { BriefingChevron } from "../session-page/SessionBriefing"

const REPORT: Briefing = { at: "2026-01-02T10:00:00Z", status: "Built", answeredAt: null, openDecisions: 2 }
const SEEN: Briefing = { ...REPORT, answeredAt: "2026-01-02T11:00:00Z" }
const DECISION: SessionDecision = { code: "D1", question: "Ship it?", background: "Tests pass.", options: ["Now", "Next week"], recommendation: "", about: "", askedAt: REPORT.at, answer: "", answeredAt: null }
const BRAINSTORM = { repo: "/repo", store: "/repo" }
const world = vi.hoisted(() => ({ briefings: {} as Record<string, unknown>, status: {} as object, areRowsLoading: false, isTabActive: true, logReads: 0 }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<object>(), useTabActive: () => world.isTabActive }))
vi.mock("@/lib/client/api/threads", async (importOriginal) => ({ ...await importOriginal<object>(), fetchBriefings: () => Promise.resolve(world.briefings) }))
vi.mock("@/features/threads/threadSessions", () => ({ useSessionRows: () => ({ rows: [], loading: world.areRowsLoading }), useThreadSessionStatus: () => ({ waiting: false, failed: false, ...world.status }) }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<object>(), fetchSessionLog: () => { world.logReads += 1; return Promise.resolve({ entries: [], decisions: [DECISION] }) } }))

const chevron = () => screen.queryByRole("button", { name: /^Briefing/ })
const isUnfolded = () => chevron()?.getAttribute("aria-expanded") === "true"
/** The chevron alone, as with a collapsed sidebar: nothing else reads the briefings. */
async function openThread() {
  const { rerender } = render(<BriefingChevron threadId="t1" />)
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  return { rerender: () => rerender(<BriefingChevron threadId="t1" />) }
}

beforeEach(() => vi.useFakeTimers())

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  resetResources()
  forgetComposerDraft(piDraftKey("t1"))
  Object.assign(world, { briefings: {}, status: {}, areRowsLoading: false, isTabActive: true, logReads: 0 })
})

it.each([
  ["a report the user has not written to since unfolds", { briefings: { t1: REPORT } }, true],
  ["open decisions the user has seen stay folded", { briefings: { t1: SEEN } }, false],
  ["a failed turn shows first", { briefings: { t1: REPORT }, status: { failed: true } }, false],
])("on entry, %s", async (_case, given, unfolds) => {
  Object.assign(world, given)
  await openThread()
  expect(isUnfolded()).toBe(unfolds)
})

it("waits for the thread's status, which may load after the briefings: a failed turn stays in view", async () => {
  Object.assign(world, { briefings: { t1: REPORT }, areRowsLoading: true })
  const { rerender } = await openThread()
  Object.assign(world, { areRowsLoading: false, status: { failed: true } })
  rerender()
  expect(isUnfolded()).toBe(false)
})

it("a thread that never reported has no briefing", async () => {
  await openThread()
  expect(chevron()).toBeNull()
})

it.each([
  ["a first report", {}, REPORT, "2"],
  ["another report", { t1: SEEN }, { ...REPORT, at: "2026-01-02T12:00:00Z", openDecisions: 3 }, "3"],
])("%s that arrives while the user chats shows its count and stays folded", async (_case, briefings, arriving, count) => {
  world.briefings = briefings
  await openThread()
  world.briefings = { t1: arriving }
  await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
  expect(chevron()?.textContent).toBe(count)
  expect(isUnfolded()).toBe(false)
})

it("Escape folds the briefing", async () => {
  world.briefings = { t1: REPORT }
  await openThread()
  act(() => { fireEvent.keyDown(document.body, { key: "Escape" }) })
  expect(isUnfolded()).toBe(false)
})

it("a picked option waits in the composer, another one replaces it, and picked again it is gone", async () => {
  vi.useRealTimers()
  render(<BriefingPanel threadId="t1" brainstormRef={BRAINSTORM} />)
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
  render(<BriefingPanel threadId="t1" brainstormRef={BRAINSTORM} />)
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
  render(<BriefingPanel threadId="t1" brainstormRef={BRAINSTORM} />)
  fireEvent.click(await waitFor(() => screen.getByRole("button", { name: /Next week/ })))
  expect(composerDraftText(piDraftKey("t1"))).toBe("And hurry\n\nD1 Ship it? → O2 Next week")
})

it("an unfolded briefing stops reading the log while its tab is in the background", async () => {
  const panel = () => <BriefingPanel threadId="t1" brainstormRef={BRAINSTORM} />
  const { rerender } = render(panel())
  await act(async () => { await vi.advanceTimersByTimeAsync(3_000) })
  world.isTabActive = false
  rerender(panel())
  const readsBefore = world.logReads
  await act(async () => { await vi.advanceTimersByTimeAsync(30_000) })
  expect(readsBefore).toBeGreaterThan(1)
  expect(world.logReads).toBe(readsBefore)
})
