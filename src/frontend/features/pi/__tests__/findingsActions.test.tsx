// What a user does with findings in the Findings view, against a faked backend that keeps which findings are open.
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import type { Explanation, FindingDetails, FindingHead, FindingRef, FindingSection, FindingsPanel, PanelSection } from "@/lib/client"
import { FindingsView } from "../useThreadFindings"

const client = vi.hoisted(() => ({
  readFindingsPanel: vi.fn(), readFindingDetails: vi.fn(), dismissFindings: vi.fn(), reopenFindings: vi.fn(), startFindingsCleanUp: vi.fn(),
  fetchPiRepositories: vi.fn(async () => [{ name: "shop", path: "/git/shop" }]),
}))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client")>(), ...client }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => true }))
vi.mock("@/features/editor/FilePanel", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/features/editor/FilePanel")>(), usePanelTabShown: () => true, useOpenFile: () => vi.fn(),
}))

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
const ALL_OPEN = [LOST, LOCK, SLOW, LABEL, EXPLORED]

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
  render(<FindingsView repo={REPO} ownIds={["thread-1"]} onFix={onFix} />, { wrapper: UndoDeleteProvider })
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

it("hands on one finding with evidence, explanation and only the recommended solution", async () => {
  const onFix = await renderView()
  await press("Fix finding 1", within(screen.getByRole("list", { name: "Reported findings" })))
  expect(onFix).toHaveBeenCalledTimes(1)
  const [message] = onFix.mock.calls[0]
  for (const part of ["Data lost", "src/lock.ts:12", "shop unlock", "still locked", EXPLANATION.problem, "Compare versions", "Refuse an old save.", "It needs no lock."]) {
    expect(message).toContain(part)
  }
  expect(message).not.toContain("Lock the row")
})

it("hands on a selection as one message, with the evidence of findings without an explanation", async () => {
  const onFix = await renderView()
  select("Select finding 2")
  select("Select all medium findings")
  expect(client.readFindingDetails).not.toHaveBeenCalled()
  await press("Fix", selection())
  expect(client.readFindingDetails).toHaveBeenCalledExactlyOnceWith(REPO, [LOCK, SLOW, LABEL].map(refOf))
  expect(onFix).toHaveBeenCalledTimes(1)
  const [message] = onFix.mock.calls[0]
  for (const part of ["Lock leaks", "Slow list", "Odd label", "src/lock.ts:12"]) expect(message).toContain(part)
  expect(message).not.toContain("Explanation")
})

it("hands on all findings of the panel, collapsed ones included, in one message", async () => {
  const onFix = await renderView()
  select("Select all findings")
  await press("Fix", selection())
  expect(onFix).toHaveBeenCalledTimes(1)
  for (const { title } of ALL_OPEN) expect(onFix.mock.calls[0][0]).toContain(title)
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
  select("Select all speed findings")
  select("Select finding 2")
  await press("Dismiss", selection())
  await giveReason("Dismiss 2 findings", "Known")
  await settle(UNDO_MS)
  expect(client.dismissFindings).toHaveBeenCalledExactlyOnceWith(REPO, [LOCK, EXPLORED].map(refOf), "Known")
})

it("dismisses all of the panel, the collapsed medium ones included, asked once with the number", async () => {
  await renderView()
  select("Select all findings")
  await press("Dismiss", selection())
  await giveReason("Dismiss 5 findings")
  expect(screen.queryByRole("button", { name: /^Medium/ })).toBeNull()
  await settle(UNDO_MS)
  expect(client.dismissFindings).toHaveBeenCalledExactlyOnceWith(REPO, ALL_OPEN.map(refOf), "")
})

it("sends nothing on undo and brings the findings back, an opened one with its present details", async () => {
  await renderView()
  await press(/Lock leaks/)
  select("Select all high findings")
  await press("Dismiss", selection())
  await giveReason("Dismiss finding 2")
  expect(screen.queryByText("Lock leaks")).toBeNull()
  client.readFindingDetails.mockImplementation(async (_repo: string, refs: FindingRef[]) => refs.map((ref) => ({ ...detailsOf(ref), problem: "Now worse." })))
  await press("Undo")
  await settle(REFRESH_MS)
  expect(client.dismissFindings).not.toHaveBeenCalled()
  expect(screen.getByText("Lock leaks")).toBeInTheDocument()
  expect(screen.getByText("Now worse.")).toBeInTheDocument()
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
  await giveReason("Dismiss 5 findings")
  await settle(UNDO_MS)
  expect(screen.getByRole("status")).toHaveTextContent("The exploration is locked")
  expect(screen.getByText("Twice parsed")).toBeInTheDocument()
  expect(screen.queryByText("Lock leaks")).toBeNull()
  expect(screen.queryByRole("button", { name: /^Medium/ })).toBeNull()
})

it("keeps a finding selected that moves to another group, and drops one that is no longer open", async () => {
  await renderView()
  select("Select finding 2")
  select("Select all speed findings")
  open = [{ ...LOCK, impact: "critical" }, SLOW]
  await settle(REFRESH_MS)
  expect(selection().getByText("1 selected")).toBeInTheDocument()
  expect(screen.getByRole("checkbox", { name: "Select finding 2" })).toBeChecked()
  open = [...open, EXPLORED]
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

it("reopens a finding the explainer closed, which moves to the open ones and stays unfolded", async () => {
  const flag = head("7", "Unused flag", { closedReason: "The deploy script reads it." })
  closed = [flag]
  await renderView()
  await press("Closed by the explainer 1")
  await press(/Unused flag/)
  client.readFindingDetails.mockImplementation(async (_repo: string, refs: FindingRef[]) => refs.map((ref) => ({ ...detailsOf(ref), problem: "Open again." })))
  await press("Reopen finding 7")
  expect(client.reopenFindings).toHaveBeenCalledExactlyOnceWith(REPO, [refOf(flag)])
  const reported = within(screen.getByRole("list", { name: "Reported findings" }))
  expect(reported.getByText("Unused flag")).toBeInTheDocument()
  expect(reported.getByText("Open again.")).toBeInTheDocument()
})

it("reads the panel again after a refused reopening and says why", async () => {
  closed = [head("7", "Unused flag")]
  await renderView()
  await press("Closed by the explainer 1")
  client.reopenFindings.mockRejectedValue(new Error("The log is locked"))
  client.readFindingsPanel.mockClear()
  await press("Reopen finding 7")
  expect(client.readFindingsPanel).toHaveBeenCalled()
  expect(screen.getByRole("alert")).toHaveTextContent("The log is locked")
  expect(screen.getByText("Unused flag")).toBeInTheDocument()
})
