// The Findings view against a faked backend: what stands where, what is read only once opened, and that a hidden panel reads nothing.
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import type { FindingDetails, FindingHead, FindingSection, FindingsPanel } from "@/lib/client"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { FindingsView, useThreadFindings } from "../useThreadFindings"

const client = vi.hoisted(() => ({ readFindingsPanel: vi.fn(), readFindingDetails: vi.fn(), fetchPiRepositories: vi.fn(async () => [{ name: "shop", path: "/git/shop" }]) }))
const panelTab = vi.hoisted(() => ({ isShown: true, openFile: vi.fn() }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client")>(), ...client }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => true }))
vi.mock("@/features/editor/FilePanel", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/features/editor/FilePanel")>(),
  usePanelTabShown: (id: string) => id === "findings" && panelTab.isShown,
  useOpenFile: () => panelTab.openFile,
}))

vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({ ...await importOriginal<object>(), useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

const OWN_IDS = ["harness-1", "thread-1"]
const REPORTED = "shop/explorations/reported"
const SEARCH = "shop/explorations/search"
const REFRESH_MS = 10_000

function head(number: string, title: string, fields: Partial<FindingHead> = {}): FindingHead {
  return {
    exploration: REPORTED, id: `finding-${number}`, number, category: "bug", impact: "high", title, place: "", gain: null, complexity: null,
    sightings: 1, isOutdated: false, explanationState: "none", explanation: null, closedReason: "", ...fields,
  }
}

function details(finding: FindingHead, fields: Partial<FindingDetails> = {}): FindingDetails {
  const { exploration, id, number, category, impact, title, gain, complexity, explanationState, isOutdated } = finding
  return {
    exploration, id, number, category, impact, title, gain, complexity, explanationState, isOutdated, problem: "", evidence: [], statusReason: "",
    explanation: null, proposedChange: "", expectedGain: "", addedComplexity: "", session: "", chat: "", task: "", wave: "", plan: "", sightings: [], ...fields,
  }
}

const shownSection = (...findings: FindingHead[]): FindingSection => ({ refs: findings.map(({ exploration, id }) => ({ exploration, id })), findings })
const collapsed = (section: FindingSection): FindingSection => ({ ...section, findings: null })

function panelOf(fields: Partial<FindingsPanel> = {}): FindingsPanel {
  const empty = shownSection()
  return {
    scope: "own", important: empty, medium: empty, closedByExplainer: empty, explorations: [], exploration: null, explored: empty, categories: [], isCleanUpRunning: false, ...fields,
  }
}

function renderView(repo = "/git/shop") {
  return render(<FindingsView repo={repo} ownIds={OWN_IDS} onFix={vi.fn()} />, { wrapper: UndoDeleteProvider })
}

const isBefore = (first: Element, second: Element) => Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => void stored.set(key, value), removeItem: (key: string) => void stored.delete(key),
  })
  client.readFindingsPanel.mockReset()
  client.readFindingDetails.mockReset()
  panelTab.openFile.mockReset()
  panelTab.isShown = true
})

afterEach(() => { vi.useRealTimers() })

it("shows critical before high, and medium ones as a number until opened, which reads them", async () => {
  const medium = shownSection(head("3", "Slow list", { impact: "medium" }), head("4", "Odd label", { impact: "medium" }))
  client.readFindingsPanel.mockImplementation(async (_repo: string, { open }: { open: string[] }) => panelOf({
    important: shownSection(head("2", "Data lost", { impact: "critical" }), head("1", "Lock leaks")),
    medium: open.includes("medium") ? medium : collapsed(medium),
  }))
  renderView()
  const critical = await screen.findByRole("heading", { name: "critical" })
  const high = screen.getByRole("heading", { name: "high" })
  expect(isBefore(critical, screen.getByText("Data lost"))).toBe(true)
  expect(isBefore(screen.getByText("Data lost"), high)).toBe(true)
  expect(isBefore(high, screen.getByText("Lock leaks"))).toBe(true)
  expect(client.readFindingsPanel).toHaveBeenCalledWith("/git/shop", { sessions: OWN_IDS, exploration: undefined, open: [] })
  expect(screen.queryByText("Slow list")).toBeNull()

  fireEvent.click(screen.getByRole("button", { name: "Medium 2" }))
  expect(await screen.findByText("Slow list")).toBeInTheDocument()
  expect(client.readFindingsPanel).toHaveBeenLastCalledWith("/git/shop", { sessions: OWN_IDS, exploration: undefined, open: ["medium"] })
})

it("shows why the explainer closed a finding", async () => {
  client.readFindingsPanel.mockImplementation(async (_repo: string, { open }: { open: string[] }) => {
    const closed = shownSection(head("5", "Unused flag", { closedReason: "The flag is read by the deploy script." }))
    return panelOf({ closedByExplainer: open.includes("closedByExplainer") ? closed : collapsed(closed) })
  })
  renderView()
  fireEvent.click(await screen.findByRole("button", { name: "Closed by the explainer 1" }))
  expect(await screen.findByText("The flag is read by the deploy script.")).toBeInTheDocument()
})

it("shows an explanation without opening the finding, the recommended solution marked", async () => {
  const explanation = {
    problem: "Two saves overwrite each other.", impact: "Anyone with two tabs.", recommended: 1, recommendation: "It needs no lock.",
    solutions: [{ title: "Lock the row", description: "Take a lock.", effort: "high" }, { title: "Compare versions", description: "Refuse an old save.", effort: "small" }],
  }
  client.readFindingsPanel.mockResolvedValue(panelOf({ important: shownSection(head("1", "Lost save", { explanationState: "explained", explanation })) }))
  renderView()
  expect(await screen.findByText("Two saves overwrite each other.")).toBeInTheDocument()
  const [first, second] = within(screen.getByRole("region", { name: "Solutions" })).getAllByRole("listitem")
  expect(first).not.toHaveTextContent("recommended")
  expect(second).toHaveTextContent("recommended")
  expect(second).toHaveTextContent("It needs no lock.")
})

it("says which findings are being explained and which could not be", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({
    important: shownSection(head("1", "Lock leaks", { explanationState: "waiting" }), head("2", "Data lost", { explanationState: "failed" })),
  }))
  renderView()
  const [waiting, failed] = await screen.findAllByRole("listitem")
  expect(waiting).toHaveTextContent("Being explained")
  expect(failed).toHaveTextContent("Could not be explained")
})

it("says under Local that the repository's findings are shown, not under Global", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({ scope: "repository", important: shownSection(head("1", "Lock leaks")) }))
  renderView()
  expect(await screen.findByText(/This session has no findings/)).toBeInTheDocument()
  expect(screen.getByText("Lock leaks")).toBeInTheDocument()

  fireEvent.click(screen.getByRole("button", { name: "Global" }))
  expect(await screen.findByText("Lock leaks")).toBeInTheDocument()
  expect(screen.queryByText(/This session has no findings/)).toBeNull()
  expect(client.readFindingsPanel).toHaveBeenLastCalledWith("/git/shop", { sessions: undefined, exploration: undefined, open: [] })
})

it("nests an exploration's findings by gain and complexity, unrated ones last, without their impact", async () => {
  const rated = (number: string, title: string, gain: FindingHead["gain"], complexity: FindingHead["complexity"]) =>
    head(number, title, { exploration: SEARCH, category: "Simplification", gain, complexity, place: `src/${number}.ts:7` })
  client.readFindingsPanel.mockResolvedValue(panelOf({
    explorations: [SEARCH], exploration: SEARCH,
    explored: shownSection(rated("1", "Merge parsers", "high", "small"), rated("2", "Drop cache", "high", "high"), rated("3", "Rename", null, null)),
  }))
  renderView()
  const category = await screen.findByRole("region", { name: "Simplification" })
  expect(within(category).getAllByText(/ gain$| complexity$|^Not rated$/).map((label) => label.textContent))
    .toEqual(["High gain", "Small complexity", "High complexity", "Not rated"])
  const highGain = screen.getByText("High gain").closest("li")!
  expect(highGain).toHaveTextContent("Merge parsers")
  expect(highGain).toHaveTextContent("Drop cache")
  expect(highGain).not.toHaveTextContent("Rename")
  expect(screen.getByText("Not rated").closest("li")).toHaveTextContent("Rename")
  expect(screen.getByText("src/1.ts:7")).toBeInTheDocument()
  expect(within(category).queryByText(/impact/i)).toBeNull()
})

it("asks for the exploration picked", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({ explorations: [SEARCH, "shop/explorations/old"], exploration: SEARCH }))
  renderView()
  fireEvent.click(await screen.findByRole("button", { name: "Exploration" }))
  fireEvent.click(screen.getByRole("option", { name: "old" }))
  await vi.waitFor(() => expect(client.readFindingsPanel).toHaveBeenLastCalledWith("/git/shop", { sessions: OWN_IDS, exploration: "shop/explorations/old", open: [] }))
})

it("marks findings seen more than once and those that may be outdated", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({ important: shownSection(head("1", "Lock leaks", { sightings: 3, isOutdated: true }), head("2", "Data lost")) }))
  renderView()
  const [repeated, single] = await screen.findAllByRole("listitem")
  expect(repeated).toHaveTextContent("seen 3 times")
  expect(repeated).toHaveTextContent("may be outdated")
  expect(single).not.toHaveTextContent(/seen|outdated/)
})

it("shows an opened finding's problem, evidence, task and plan, and opens a file at its line in the checkout", async () => {
  const finding = head("1", "Lock leaks")
  client.readFindingsPanel.mockResolvedValue(panelOf({ important: shownSection(finding) }))
  client.readFindingDetails.mockResolvedValue([details(finding, {
    problem: "The lock stays.", task: "task-9", plan: "plan-4",
    evidence: [{ file: "src/lock.ts", line: 12 }, { command: "shop unlock", input: "key 7", output: "still locked" }],
  })])
  renderView("/git/shop/src")
  const row = await screen.findByRole("button", { name: /Lock leaks/ })
  expect(client.readFindingDetails).not.toHaveBeenCalled()
  fireEvent.click(row)
  expect(await screen.findByText("The lock stays.")).toBeInTheDocument()
  expect(client.readFindingDetails).toHaveBeenCalledWith("/git/shop/src", [{ exploration: REPORTED, id: "finding-1" }])
  expect(screen.getByText("shop unlock")).toBeInTheDocument()
  expect(screen.getByRole("region", { name: "Input" })).toHaveTextContent("key 7")
  expect(screen.getByRole("region", { name: "Output" })).toHaveTextContent("still locked")
  expect(screen.getByText("task-9")).toBeInTheDocument()
  expect(screen.getByText("plan-4")).toBeInTheDocument()

  fireEvent.click(screen.getByRole("button", { name: "src/lock.ts:12" }))
  expect(panelTab.openFile).toHaveBeenCalledWith("/git/shop/src/lock.ts", 12)
})

it("keeps a finding open across a refresh without reading its details again", async () => {
  vi.useFakeTimers()
  const finding = head("1", "Lock leaks")
  client.readFindingsPanel.mockImplementation(async () => panelOf({ important: shownSection({ ...finding }) }))
  client.readFindingDetails.mockResolvedValue([details(finding, { problem: "The lock stays." })])
  renderView()
  await act(() => vi.advanceTimersByTimeAsync(0))
  fireEvent.click(screen.getByRole("button", { name: /Lock leaks/ }))
  await act(() => vi.advanceTimersByTimeAsync(0))

  client.readFindingsPanel.mockImplementation(async () => panelOf({ important: shownSection(head("2", "Data lost", { impact: "critical" }), { ...finding }) }))
  await act(() => vi.advanceTimersByTimeAsync(REFRESH_MS))
  expect(screen.getByText("Data lost")).toBeInTheDocument()
  expect(screen.getByText("The lock stays.")).toBeInTheDocument()
  expect(client.readFindingDetails).toHaveBeenCalledTimes(1)
})

it("lists per category what became of its findings once opened", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({ categories: [{ category: "naming", reported: 9, fixed: 1, dismissed: 6, notReal: 2, open: 0 }] }))
  renderView()
  fireEvent.click(await screen.findByRole("button", { name: "By category" }))
  const naming = within(screen.getByRole("list", { name: "Reported findings by category" })).getByRole("listitem")
  for (const figure of ["naming", "9 reported", "1 fixed", "6 dismissed", "2 not real"]) expect(naming).toHaveTextContent(figure)
})

it("drops the other scope's findings in every view when one switches, also while the new read fails", async () => {
  client.readFindingsPanel.mockImplementation(async (_repo: string, { sessions }: { sessions?: string[] }) => {
    if (!sessions) throw new Error("genai-host is down")
    return panelOf({ important: shownSection(head("1", "Lock leaks")) })
  })
  const view = <FindingsView repo="/git/shop" ownIds={OWN_IDS} onFix={vi.fn()} />
  render(<>{view}{view}</>, { wrapper: UndoDeleteProvider })
  expect(await screen.findAllByText("Lock leaks")).toHaveLength(2)
  fireEvent.click(screen.getAllByRole("button", { name: "Global" })[0])
  const alerts = await screen.findAllByRole("alert")
  expect(alerts).toHaveLength(2)
  expect(alerts[0]).toHaveTextContent("genai-host is down")
  expect(screen.queryByText("Lock leaks")).toBeNull()
})

it("points to /explore when the repository has no finding at all", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({ scope: "repository" }))
  renderView()
  expect(await screen.findByText(/No findings yet/)).toBeInTheDocument()
})

it("reads nothing while hidden, and at once when shown", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf())
  panelTab.isShown = false
  const { rerender } = renderView()
  expect(client.readFindingsPanel).not.toHaveBeenCalled()
  panelTab.isShown = true
  rerender(<FindingsView repo="/git/shop" ownIds={OWN_IDS} onFix={vi.fn()} />)
  expect(await screen.findByText(/No findings yet/)).toBeInTheDocument()
})

it("opens and closes with the key `i`", async () => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
  client.readFindingsPanel.mockResolvedValue(panelOf())
  const onFix = vi.fn()
  const Findings = () => useThreadFindings("thread-1", "/git/shop", onFix)
  render(<FilePanelProvider><main><Findings /></main><FilePanelSlot /></FilePanelProvider>, { wrapper: UndoDeleteProvider })
  expect(screen.queryByText(/No findings yet/)).toBeNull()
  fireEvent.keyDown(document.body, { key: "i" })
  expect(await screen.findByText(/No findings yet/)).toBeInTheDocument()
  fireEvent.keyDown(document.body, { key: "i" })
  expect(screen.queryByText(/No findings yet/)).toBeNull()
})
