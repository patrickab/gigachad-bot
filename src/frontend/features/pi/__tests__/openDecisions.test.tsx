// The open decisions of a session, and what picking or rejecting does to the composer's draft.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { stagedChips } from "@/features/conversation/composer/composerChips"
import { composerDraftText, forgetComposerDraft, updateComposerDraft } from "@/features/conversation/composer/useComposerDraft"
import { closeView, openViews } from "@/components/ui/snap-view/openViews"
import { briefingsResource, resetResources } from "@/lib/client"
import type { Briefing, SessionDecision } from "@/lib/domain/threads"
import { piDraftKey } from "../composerInput"
import { OpenCount } from "../session-page/OpenCount"
import { OpenDecisions } from "../session-page/OpenDecisions"
import { leaveOverview, showOverview } from "../session-page/shownOverviews"
import { useSessionLog } from "../session-page/useSessionLog"

const REPORT: Briefing = { at: "2026-01-02T10:00:00Z", status: "Built", answeredAt: null, openDecisions: 2 }
const SEEN: Briefing = { ...REPORT, answeredAt: "2026-01-02T11:00:00Z" }
const DECISION: SessionDecision = { code: "D1", question: "Ship it?", background: "Tests pass.", options: ["Now", "Next week"], recommendation: "", about: "", askedAt: REPORT.at, answer: "", answeredAt: null, topic: "" }
const BRAINSTORM = { repo: "/repo", store: "/repo" }
const world = vi.hoisted(() => ({ briefings: {} as Record<string, unknown>, isTabActive: true, logReads: 0, entries: [] as object[], rejected: [] as string[], decisions: null as object[] | null, isRefused: false }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<object>(), useTabActive: () => world.isTabActive }))
vi.mock("@/lib/client/api/threads", async (importOriginal) => ({ ...await importOriginal<object>(), fetchBriefings: () => Promise.resolve(world.briefings) }))
vi.mock("@/features/threads/threadSessions", () => ({ useSessionRows: () => ({ rows: [], loading: false }) }))
vi.mock("@/lib/client", async (importOriginal) => ({ 
  ...await importOriginal<object>(),
  fetchSessionLog: () => { world.logReads += 1; return Promise.resolve({ entries: world.entries, decisions: world.decisions ?? [DECISION], topics: [] }) },
  rejectDecision: (_threadId: string, { code }: { code: string }) => {
    if (world.isRefused) return Promise.reject(new Error("Offline"))
    world.rejected.push(code)
    return Promise.resolve()
  },
}))

const pressLine = async (name = /Ship it/) => fireEvent.click(await screen.findByRole("button", { name }))
const pressChoice = async (name: RegExp) => { await pressLine(); fireEvent.click(screen.getByRole("button", { name })) }
function Waiting() {
  const { value: log } = useSessionLog("t1", world.isTabActive)
  return log ? <OpenDecisions threadId="t1" brainstormRef={BRAINSTORM} log={log} /> : null
}
const renderWaiting = () => render(<Waiting />)

beforeEach(() => vi.useFakeTimers())

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  resetResources()
  forgetComposerDraft(piDraftKey("t1"))
  Object.assign(world, { briefings: {}, isTabActive: true, logReads: 0, entries: [], rejected: [], decisions: null, isRefused: false })
})

it("a picked option waits in the composer, another one replaces it, and picked again it is gone", async () => {
  vi.useRealTimers()
  world.briefings = { t1: SEEN }
  renderWaiting()
  const labels = () => stagedChips(piDraftKey("t1")).map(({ label }) => label)
  await pressChoice(/^O1 Now/)
  await pressChoice(/^O2 Next week/)
  expect(labels()).toEqual(["D1 · O2"])
  await pressChoice(/^O2 Next week/)
  expect(labels()).toEqual([])
})

it.each([
  ["yes or no without options", { options: [] }, ["Yes", "No"]],
  ["yes or no when a single option leaves no choice", { options: ["Now, without tests"] }, ["Yes", "No"]],
  ["its options", {}, ["O1 Now", "O2 Next week"]],
])("pressing a line shows %s", async (_case, fields, choices) => {
  vi.useRealTimers()
  Object.assign(world, { briefings: { t1: SEEN }, decisions: [{ ...DECISION, ...fields }] })
  renderWaiting()
  await pressLine()
  expect(within(screen.getByRole("group", { name: "Answers to D1" })).getAllByRole("button").map(({ textContent }) => textContent)).toEqual(choices)
})

it("one press ticks a to-do off, and an open question waits for the user's own words", async () => {
  vi.useRealTimers()
  Object.assign(world, { briefings: { t1: SEEN }, decisions: [{ ...DECISION, code: "A5", question: "Run /reload", options: [] }, { ...DECISION, code: "Q2", question: "Which name?", options: [] }] })
  renderWaiting()
  await pressLine(/Run \/reload/)
  expect(composerDraftText(piDraftKey("t1"))).toBe("A5 Run /reload → Done")
  expect(screen.queryByRole("button", { name: /Which name/ })).toBeNull()
})

it("only a line with context has details, and an older recommendation is not shown", async () => {
  vi.useRealTimers()
  Object.assign(world, { briefings: { t1: SEEN }, decisions: [{ ...DECISION, background: "", recommendation: "I recommend it" }, { ...DECISION, code: "D2" }] })
  renderWaiting()
  expect((await screen.findByRole("article", { name: /^D1/ })).textContent).not.toContain("I recommend it")
  expect(screen.queryByRole("button", { name: "Details of D1" })).toBeNull()
  expect(screen.queryByText("Tests pass.")).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "Details of D2" }))
  expect(await screen.findByText("Tests pass.")).toBeTruthy()
})

it("selecting an option's text does not pick it, a key does", async () => {
  vi.useRealTimers()
  world.briefings = { t1: SEEN }
  renderWaiting()
  await pressLine()
  const now = screen.getByRole("button", { name: /^O1 Now/ })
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
  await pressChoice(/^O2 Next week/)
  expect(composerDraftText(piDraftKey("t1"))).toBe("And hurry\n\nD1 Ship it? → O2 Next week")
})

it("a rejected decision goes with its picked answer", async () => {
  vi.useRealTimers()
  world.briefings = { t1: SEEN }
  renderWaiting()
  await pressChoice(/^O1 Now/)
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

it("rejecting the last open decision takes the whole list away, before the log is read again", async () => {
  vi.useRealTimers()
  world.briefings = { t1: SEEN }
  renderWaiting()
  const list = await screen.findByRole("region", { name: "Open for you" })
  fireEvent.click(screen.getByRole("button", { name: "Reject D1" }))
  expect(list.isConnected).toBe(false)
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
  rerender(<Waiting />)
  const readsBefore = world.logReads
  await act(async () => { await vi.advanceTimersByTimeAsync(30_000) })
  expect(readsBefore).toBeGreaterThan(1)
  expect(world.logReads).toBe(readsBefore)
})

it("the answered decision is gone as soon as the briefings are read after the message", async () => {
  world.briefings = { t1: SEEN }
  renderWaiting()
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  expect(screen.getByRole("region", { name: "Open for you" })).toBeTruthy()

  Object.assign(world, { briefings: { t1: { ...SEEN, openDecisions: 0 } }, decisions: [] })
  await act(async () => { await briefingsResource.load(); await vi.advanceTimersByTimeAsync(0) })
  expect(screen.queryByRole("region", { name: "Open for you" })).toBeNull()
})

it("the chat counts what is open and shows it beside itself, the overview counts nothing", async () => {
  world.briefings = { t1: SEEN }
  render(<OpenCount threadId="t1" />)
  await act(async () => { await vi.advanceTimersByTimeAsync(0) })
  fireEvent.click(screen.getByRole("button", { name: "2 open" }))
  expect(openViews.get().map(({ kind }) => kind)).toEqual(["session-work"])
  act(() => showOverview("t1"))
  expect(screen.queryByRole("button")).toBeNull()
  act(() => { leaveOverview("t1"); openViews.get().forEach(({ id }) => closeView(id)) })
})
