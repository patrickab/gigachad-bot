// What a user does with findings in the findings overview, against a faked backend that keeps which findings are open.
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { frontTab, showContent } from "@/components/ui/snap-view/content"
import { closeView, openViews } from "@/components/ui/snap-view/openViews"
import { SnapContentLayer, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import type { Explanation, FindingDetails, FindingHead, FindingRef, FindingSection, FindingsPanel, PanelSection } from "@/lib/client"
import { FindingsOverview } from "../findings/FindingsOverview"
import { FindingPage } from "../findings/FindingPage"
import { findingPath } from "../findings/findingLevels"
import { findingsView } from "../findings/snapFindingsView"
import { frontThread } from "../frontThread"

const client = vi.hoisted(() => ({
  readFindingsPanel: vi.fn(), readFindingDetails: vi.fn(), dismissFindings: vi.fn(), reopenFindings: vi.fn(), startFindingsCleanUp: vi.fn(),
  fetchPiRepositories: vi.fn(async () => [{ name: "shop", path: "/git/shop", worktrees_path: "/git/worktrees/shop" }]),
}))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client")>(), ...client }))

const REPO = "/git/shop"
const REPORTED = "shop/explorations/reported"
const SEARCH = "shop/explorations/search"
const UNDO_MS = 6000
const REFRESH_MS = 10_000

const EXPLANATION: Explanation = {
  problem: "Two saves overwrite each other.", impact: "Anyone with two tabs.", recommended: 1, recommendation: "It needs no lock.",
  solutions: [{ title: "Lock the row", description: "Take a lock.", effort: "high" }, { title: "Compare versions", description: "Refuse an old save.", effort: "small" }],
}

function head(number: string, title: string, fields: Partial<FindingHead> = {}): FindingHead {
  return {
    exploration: REPORTED, id: `finding-${number}`, number, category: "bug", impact: "high", title, place: "", gain: null, complexity: null,
    sightings: 1, isOutdated: false, explanationState: "none", explanation: null, closedReason: "", ...fields,
  }
}

const refOf = ({ exploration, id }: FindingRef): FindingRef => ({ exploration, id })
const isSame = (one: FindingRef, other: FindingRef) => one.exploration === other.exploration && one.id === other.id

const LOST = head("1", "Data lost", { impact: "critical" })
const LOCK = head("2", "Lock leaks")
const SLOW = head("3", "Slow list", { impact: "medium" })
const LABEL = head("4", "Odd label", { impact: "medium" })
const EXPLORED = head("1", "Twice parsed", { exploration: SEARCH, category: "speed" })
const REPORTED_OPEN = [LOST, LOCK, SLOW, LABEL]
const ALL_OPEN = [...REPORTED_OPEN, EXPLORED]

/** What the faked backend holds, changed by its dismissals and reopenings. */
let open: FindingHead[]
let closed: FindingHead[]
let isCleanUpRunning: boolean

function panelNow(opened: readonly PanelSection[]): FindingsPanel {
  const section = (findings: FindingHead[], isFilled = true): FindingSection => ({ refs: findings.map(refOf), findings: isFilled ? findings : null })
  const reported = open.filter(({ exploration }) => exploration === REPORTED)
  return {
    scope: "own", explorations: [SEARCH], exploration: SEARCH, categories: [], isCleanUpRunning,
    important: section(reported.filter(({ impact }) => impact !== "medium")),
    medium: section(reported.filter(({ impact }) => impact === "medium"), opened.includes("medium")),
    closedByExplainer: section(closed, opened.includes("closedByExplainer")),
    explored: section(open.filter(({ exploration }) => exploration === SEARCH)),
  }
}

function detailsOf(ref: FindingRef): FindingDetails {
  const finding = [...ALL_OPEN, ...open, ...closed].find((candidate) => isSame(candidate, ref))
  if (!finding) throw new Error(`no finding ${ref.id}`)
  const { exploration, id, number, category, impact, title, gain, complexity, isOutdated } = finding
  return {
    exploration, id, number, category, impact, title, gain, complexity, isOutdated, problem: `${title}: what is wrong.`, statusReason: "",
    evidence: [{ file: "src/lock.ts", line: 12 }, { command: "shop unlock", output: "still locked" }],
    explanationState: finding === LOST ? "explained" : "none", explanation: finding === LOST ? EXPLANATION : null,
    proposedChange: "", expectedGain: "", addedComplexity: "", session: "", chat: "", task: "", wave: "", plan: "", sightings: [],
  }
}

const settle = (milliseconds = 0) => act(() => vi.advanceTimersByTimeAsync(milliseconds))

async function press(name: string | RegExp, within_: Pick<typeof screen, "getByRole"> = screen) {
  fireEvent.click(within_.getByRole("button", { name }))
  await settle()
}

const select = (name: string) => fireEvent.click(screen.getByRole("checkbox", { name }))
const selection = () => within(screen.getByRole("group", { name: "Selected findings" }))

/** Answer the question for a reason, which must name `title`. */
async function giveReason(title: string, reason = "") {
  expect(screen.getByText(title)).toBeInTheDocument()
  const field = screen.getByRole("textbox", { name: "Reason (optional)" })
  fireEvent.change(field, { target: { value: reason } })
  const form = field.closest("form")
  if (form === null) throw new Error("The reason is asked for outside a form")
  await press("Dismiss", within(form))
}

async function renderView() {
  const onFix = vi.fn<(message: string) => void>()
  frontThread.set({ threadId: "thread-1", repo: REPO, insert: onFix, openFile: vi.fn() })
  render(<FindingsOverview isShown shownPath={null} onOpen={vi.fn()} />, { wrapper: UndoDeleteProvider })
  await settle()
  return onFix
}

beforeEach(() => {
  vi.useFakeTimers()
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => void stored.set(key, value), removeItem: (key: string) => void stored.delete(key),
  })
  open = [...ALL_OPEN]
  closed = []
  isCleanUpRunning = false
  client.readFindingsPanel.mockReset().mockImplementation(async (_repo: string, request: { open: PanelSection[] }) => panelNow(request.open))
  client.readFindingDetails.mockReset().mockImplementation(async (_repo: string, refs: FindingRef[]) => refs.map(detailsOf))
  client.dismissFindings.mockReset().mockImplementation(async (_repo: string, refs: FindingRef[]) => {
    open = open.filter((finding) => !refs.some((ref) => isSame(ref, finding)))
  })
  client.reopenFindings.mockReset().mockImplementation(async (_repo: string, refs: FindingRef[]) => {
    const reopened = closed.filter((finding) => refs.some((ref) => isSame(ref, finding)))
    open = [...open, ...reopened.map((finding) => ({ ...finding, closedReason: "" }))]
    closed = closed.filter((finding) => !refs.some((ref) => isSame(ref, finding)))
  })
  client.startFindingsCleanUp.mockReset().mockImplementation(async () => { isCleanUpRunning = true })
})

afterEach(() => { vi.useRealTimers() })

it("hands on one finding by its number, with how to read and close it", async () => {
  const onFix = await renderView()
  await press("Fix finding 1", within(screen.getByRole("list", { name: "Critical findings" })))
  expect(onFix).toHaveBeenCalledTimes(1)
  const [message] = onFix.mock.calls[0]
  for (const part of [`Fix findings [1] of \`${REPORTED}\`.`, "exploration list", "exploration settle"]) expect(message).toContain(part)
})

it("hands on all findings of the kind shown", async () => {
  const onFix = await renderView()
  select("Select all findings")
  await press("Fix", selection())
  await press("Explored 1")
  select("Select all findings")
  await press("Fix", selection())
  expect(onFix.mock.calls[0][0]).toContain(`Fix findings [1, 2, 3, 4] of \`${REPORTED}\`.`)
  expect(onFix.mock.calls[1][0]).toContain(`Fix findings [1] of \`${SEARCH}\`.`)
})

it("dismisses one finding with an empty reason once its undo has run out", async () => {
  await renderView()
  await press("Dismiss finding 2")
  await giveReason("Dismiss finding 2")
  expect(screen.queryByText("Lock leaks")).toBeNull()
  expect(screen.getByRole("status")).toHaveTextContent("Dismissed finding 2")
  expect(client.dismissFindings).not.toHaveBeenCalled()
  await settle(UNDO_MS)
  expect(client.dismissFindings).toHaveBeenCalledExactlyOnceWith(REPO, [refOf(LOCK)], "")
  expect(screen.queryByText("Lock leaks")).toBeNull()
})

it("dismisses a selection with one reason", async () => {
  await renderView()
  select("Select all medium findings")
  select("Select finding 2")
  await press("Dismiss", selection())
  await giveReason("Dismiss 3 findings", "Known")
  await settle(UNDO_MS)
  expect(client.dismissFindings).toHaveBeenCalledExactlyOnceWith(REPO, [LOCK, SLOW, LABEL].map(refOf), "Known")
})

it("dismisses all that the filters leave, asked once with the number", async () => {
  await renderView()
  select("Select all findings")
  await press("Dismiss", selection())
  await giveReason("Dismiss 4 findings")
  await settle(UNDO_MS)
  expect(client.dismissFindings).toHaveBeenCalledExactlyOnceWith(REPO, REPORTED_OPEN.map(refOf), "")
})

it("leaves out of a selection what a filter hides", async () => {
  const onFix = await renderView()
  select("Select all findings")
  await press("1 Critical")
  await press("Fix", selection())
  expect(onFix.mock.calls[0][0]).toContain(`Fix findings [1] of \`${REPORTED}\`.`)
})

it("sends nothing on undo and brings the findings back", async () => {
  await renderView()
  select("Select all high findings")
  await press("Dismiss", selection())
  await giveReason("Dismiss finding 2")
  expect(screen.queryByText("Lock leaks")).toBeNull()
  await press("Undo")
  await settle(REFRESH_MS)
  expect(client.dismissFindings).not.toHaveBeenCalled()
  expect(screen.getByText("Lock leaks")).toBeInTheDocument()
})

it("reads the panel again after a refused dismissal and shows what is still open, next to why", async () => {
  await renderView()
  // The reported log was written before the exploration's refused
  client.dismissFindings.mockImplementation(async () => {
    open = [EXPLORED]
    throw new Error("The exploration is locked")
  })
  select("Select all findings")
  await press("Dismiss", selection())
  await giveReason("Dismiss 4 findings")
  await settle(UNDO_MS)
  expect(screen.getByRole("status")).toHaveTextContent("The exploration is locked")
  expect(screen.queryByText("Lock leaks")).toBeNull()
  expect(screen.getByRole("button", { name: "Explored 1" })).toBeInTheDocument()
})

it("keeps a finding selected that moves to another group, and drops one that is no longer open", async () => {
  await renderView()
  select("Select finding 2")
  select("Select finding 4")
  open = [{ ...LOCK, impact: "critical" }, SLOW]
  await settle(REFRESH_MS)
  expect(selection().getByText("1 selected")).toBeInTheDocument()
  expect(screen.getByRole("checkbox", { name: "Select finding 2" })).toBeChecked()
  open = [...open, LABEL]
  await settle(REFRESH_MS)
  expect(selection().getByText("1 selected")).toBeInTheDocument()
})

it("starts a clean-up once and shows that it runs until the panel says it ended", async () => {
  await renderView()
  await press("Clean up")
  const running = screen.getByRole("button", { name: "Cleaning up…" })
  expect(running).toBeDisabled()
  fireEvent.click(running)
  expect(client.startFindingsCleanUp).toHaveBeenCalledExactlyOnceWith(REPO)
  isCleanUpRunning = false
  await settle(REFRESH_MS)
  expect(screen.getByRole("button", { name: "Clean up" })).toBeEnabled()
})

it("shows a clean-up started elsewhere", async () => {
  isCleanUpRunning = true
  await renderView()
  expect(screen.getByRole("button", { name: "Cleaning up…" })).toBeDisabled()
})

it("shows why a clean-up was refused and keeps the findings", async () => {
  client.startFindingsCleanUp.mockRejectedValue(new Error("The factory cannot be started"))
  await renderView()
  await press("Clean up")
  expect(screen.getByRole("alert")).toHaveTextContent("The factory cannot be started")
  expect(screen.getByText("Lock leaks")).toBeInTheDocument()
})

it("reopens a finding the explainer closed on its page, which then can be fixed", async () => {
  closed = [head("7", "Unused flag", { closedReason: "The deploy script reads it." })]
  frontTab.set("tab-a")
  const finding = { exploration: REPORTED, id: "finding-7" }
  const id = showContent({ ...findingsView, kind: "finding" }, { path: findingPath(REPO, { ...finding, closedReason: "The deploy script reads it." }) })
  render(<><SnapSlot id={id} /><SnapContentLayer /></>, { wrapper: UndoDeleteProvider })
  await act(() => vi.dynamicImportSettled())
  await settle()
  expect(screen.getByText("The deploy script reads it.")).toBeInTheDocument()
  await press("Reopen finding 7")
  expect(client.reopenFindings).toHaveBeenCalledExactlyOnceWith(REPO, [{ exploration: REPORTED, id: "finding-7" }])
  expect(screen.getByRole("button", { name: "Fix finding 7" })).toBeInTheDocument()
  // Stored, so a reload shows it open too, and the overview marks it
  expect(openViews.get()[0].path).toBe(findingPath(REPO, { ...finding, closedReason: "" }))
  act(() => closeView(id))
  frontTab.set(null)
})

it("says on the page why a reopening was refused", async () => {
  closed = [head("7", "Unused flag")]
  client.reopenFindings.mockRejectedValue(new Error("The log is locked"))
  render(<FindingPage onReopened={vi.fn()} isShown repo={REPO} exploration={REPORTED} id="finding-7" closedReason="The deploy script reads it." onDismissed={vi.fn()} />, { wrapper: UndoDeleteProvider })
  await settle()
  await press("Reopen finding 7")
  expect(screen.getByRole("alert")).toHaveTextContent("The log is locked")
})

it("closes the page of a dismissed finding, but not the one that took its place meanwhile", async () => {
  const onDismissed = vi.fn()
  const page = (id: string) => <FindingPage onReopened={vi.fn()} key={id} isShown repo={REPO} exploration={LOCK.exploration} id={id} closedReason="" onDismissed={onDismissed} />
  const dismissShown = async () => {
    await press(/^Dismiss finding/)
    await press("Dismiss", within(screen.getByRole("textbox", { name: "Reason (optional)" }).closest("form")!))
  }
  const { rerender } = render(page(LOCK.id), { wrapper: UndoDeleteProvider })
  await settle()
  await dismissShown()
  rerender(page(SLOW.id))
  await settle(UNDO_MS)
  expect(client.dismissFindings).toHaveBeenCalledTimes(1)
  expect(onDismissed).not.toHaveBeenCalled()

  await dismissShown()
  await settle(UNDO_MS)
  expect(client.dismissFindings).toHaveBeenCalledTimes(2)
  expect(onDismissed).toHaveBeenCalledTimes(1)
})

it("offers Fix on a page only while a thread of its repository is in front", async () => {
  const insert = vi.fn()
  const threadIn = (repo: string) => act(() => frontThread.set({ threadId: "thread-1", repo, insert, openFile: vi.fn() }))
  act(() => frontThread.set(null))
  render(<FindingPage onReopened={vi.fn()} isShown repo={REPO} exploration={LOCK.exploration} id={LOCK.id} closedReason="" onDismissed={vi.fn()} />, { wrapper: UndoDeleteProvider })
  await settle()
  const fix = () => screen.getByRole("button", { name: /^Fix finding/ })
  expect(fix()).toBeDisabled()
  threadIn("/git/another")
  expect(fix()).toBeDisabled()
  threadIn(REPO)
  fireEvent.click(fix())
  expect(insert).toHaveBeenCalledTimes(1)
})
