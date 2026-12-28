// The findings overview and a finding's page against a faked backend: what stands where, what filters, and that a collapsed sidebar reads nothing.
import { fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use
import { closeView, dockView, openView, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import type { FindingDetails, FindingHead, FindingSection, FindingsPanel } from "@/lib/client"
import { FindingPage } from "../findings/FindingPage"
import { FindingsOverview } from "../findings/FindingsOverview"
import { frontThread } from "../frontThread"

const client = vi.hoisted(() => ({ readFindingsPanel: vi.fn(), readFindingDetails: vi.fn(), fetchPiRepositories: vi.fn(async () => [{ name: "shop", path: "/git/shop", worktrees_path: "/git/worktrees/shop" }]) }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client")>(), ...client }))

const OWN_IDS = ["thread-1"]
const openFile = vi.fn()
const REPORTED = "shop/explorations/reported"
const SEARCH = "shop/explorations/search"

function head(number: string, title: string, fields: Partial<FindingHead> = {}): FindingHead {
  return {
    exploration: REPORTED, id: `finding-${number}`, number, category: "bug", impact: "high", title, place: "", gain: null, complexity: null,
    sightings: 1, isOutdated: false, explanationState: "none", explanation: null, closedReason: "", ...fields,
  }
}

function details(finding: FindingHead, fields: Partial<FindingDetails> = {}): FindingDetails {
  const { exploration, id, number, category, impact, title, gain, complexity, explanationState, isOutdated, sightings } = finding
  return {
    exploration, id, number, category, impact, title, gain, complexity, explanationState, isOutdated, sightings, problem: "", evidence: [],
    explanation: null, proposedChange: "", expectedGain: "", addedComplexity: "", task: "", plan: "", ...fields,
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

function renderView() {
  const onOpen = vi.fn()
  frontThread.set({ threadId: "thread-1", repo: "/git/shop", insert: vi.fn(), openFile })
  render(<FindingsOverview isShown shownPath={null} onOpen={onOpen} />, { wrapper: UndoDeleteProvider })
  return onOpen
}

const isBefore = (first: Element, second: Element) => Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => void stored.set(key, value), removeItem: (key: string) => void stored.delete(key),
  })
  client.readFindingsPanel.mockReset()
  client.readFindingDetails.mockReset()
  openFile.mockReset()
})

afterEach(() => { frontThread.set(null) })

const EXPLANATION = {
  problem: "Two **saves** overwrite each other.", impact: "Anyone with two tabs.", recommended: 1, recommendation: "It needs no lock.",
  solutions: [{ title: "Lock the row", description: "Take a lock.", effort: "high" as const }, { title: "Compare versions", description: "Refuse an old save.", effort: "small" as const }],
}

it("asks for a thread while none was in front", () => {
  render(<FindingsOverview isShown shownPath={null} onOpen={vi.fn()} />, { wrapper: UndoDeleteProvider })
  expect(screen.getByText(/Open an agent's chat/)).toBeInTheDocument()
  expect(client.readFindingsPanel).not.toHaveBeenCalled()
})

it("shows critical before high before medium, counts them in tiles, and opens one", async () => {
  const lost = head("2", "Data lost", { impact: "critical" })
  client.readFindingsPanel.mockResolvedValue(panelOf({
    important: shownSection(lost, head("1", "Lock leaks")), medium: shownSection(head("3", "Slow list", { impact: "medium" })),
  }))
  const onOpen = renderView()
  const critical = await screen.findByRole("list", { name: "Critical findings" })
  const high = screen.getByRole("list", { name: "High findings" })
  expect(isBefore(critical, high)).toBe(true)
  expect(isBefore(high, screen.getByRole("list", { name: "Medium findings" }))).toBe(true)
  expect(screen.getByRole("button", { name: "1 Critical" })).toBeInTheDocument()
  expect(client.readFindingsPanel).toHaveBeenCalledWith("/git/shop", { sessions: OWN_IDS, exploration: undefined, open: ["medium"] })
  fireEvent.click(screen.getByRole("button", { name: "Finding 2: Data lost" }))
  expect(onOpen).toHaveBeenCalledWith("/git/shop", lost)
})

it("filters by level, category, quick wins and search", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({
    important: shownSection(head("1", "Lost save", { impact: "critical", category: "data", explanation: EXPLANATION }), head("2", "Lock leaks")),
  }))
  renderView()
  const both = () => [screen.queryByText("Lost save"), screen.queryByText("Lock leaks")].map((card) => card !== null)
  await screen.findByText("Lost save")
  for (const [name, left] of [["1 High", [false, true]], ["1 Quick", [true, false]], ["data", [true, false]]] as const) {
    fireEvent.click(screen.getByRole("button", { name }))
    expect(both()).toEqual(left)
    fireEvent.click(screen.getByRole("button", { name }))
    expect(both()).toEqual([true, true])
  }
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "lock bug" } })
  expect(both()).toEqual([false, true])
})

it.each([["category", "data"], ["level", "1 Critical"]])("shows the other findings once the last one of the chosen %s is gone", async (_kind, name) => {
  const rest = head("2", "Lock leaks")
  client.readFindingsPanel.mockResolvedValue(panelOf({ important: shownSection(head("1", "Lost save", { impact: "critical", category: "data" }), rest) }))
  frontThread.set({ threadId: "thread-1", repo: "/git/shop", insert: vi.fn(), openFile })
  const overview = (isShown: boolean) => <FindingsOverview isShown={isShown} shownPath={null} onOpen={vi.fn()} />
  const { rerender } = render(overview(true), { wrapper: UndoDeleteProvider })
  fireEvent.click(await screen.findByRole("button", { name }))
  expect(screen.queryByText("Lock leaks")).toBeNull()
  client.readFindingsPanel.mockResolvedValue(panelOf({ important: shownSection(rest) }))
  // Seen again it reads at once
  rerender(overview(false))
  rerender(overview(true))
  expect(await screen.findByText("Lock leaks")).toBeInTheDocument()
  expect(screen.queryByText("No matches")).toBeNull()
})

it("reads why the explainer closed findings once their section opens", async () => {
  client.readFindingsPanel.mockImplementation(async (_repo: string, { open }: { open: string[] }) => {
    const closed = shownSection(head("5", "Unused flag", { closedReason: "The flag is read by the deploy script." }))
    return panelOf({ closedByExplainer: open.includes("closedByExplainer") ? closed : collapsed(closed) })
  })
  renderView()
  fireEvent.click(await screen.findByRole("button", { name: /^Closed by the explainer/ }))
  expect(await screen.findByText("The flag is read by the deploy script.")).toBeInTheDocument()
})

it("says on the cards what is known about them", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({ important: shownSection(
    head("1", "Lock leaks", { explanationState: "waiting", sightings: 3 }), head("2", "Data lost", { explanationState: "failed", isOutdated: true }), head("3", "Lost save", { explanation: EXPLANATION, place: "src/save.ts:7" }),
  ) }))
  renderView()
  const [waiting, failed, explained] = within(await screen.findByRole("list", { name: "High findings" })).getAllByRole("listitem")
  expect(waiting).toHaveTextContent("seen 3 times · being explained")
  expect(failed).toHaveTextContent("may be outdated · could not be explained")
  expect(explained).toHaveTextContent("Two saves overwrite each other.")
  expect(explained).toHaveTextContent("Quick win")
  expect(explained).toHaveTextContent("save.ts:7")
})

it("says under Local that the repository's findings are shown, not under Global", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({ scope: "repository", important: shownSection(head("1", "Lock leaks")) }))
  renderView()
  expect(await screen.findByText(/This session has no findings/)).toBeInTheDocument()
  fireEvent.click(screen.getByRole("button", { name: "Global" }))
  expect(await screen.findByText("Lock leaks")).toBeInTheDocument()
  expect(screen.queryByText(/This session has no findings/)).toBeNull()
  expect(client.readFindingsPanel).toHaveBeenLastCalledWith("/git/shop", { sessions: undefined, exploration: undefined, open: ["medium"] })
})

it("drops the other scope's findings when the new read fails", async () => {
  client.readFindingsPanel.mockImplementation(async (_repo: string, { sessions }: { sessions?: string[] }) => {
    if (!sessions) throw new Error("genai-host is down")
    return panelOf({ important: shownSection(head("1", "Lock leaks")) })
  })
  renderView()
  await screen.findByText("Lock leaks")
  fireEvent.click(screen.getByRole("button", { name: "Global" }))
  expect(await screen.findByRole("alert")).toHaveTextContent("genai-host is down")
  expect(screen.queryByText("Lock leaks")).toBeNull()
})

it("ranks an exploration's findings by gain and asks for the exploration picked", async () => {
  const rated = (number: string, title: string, gain: FindingHead["gain"], complexity: FindingHead["complexity"]) => head(number, title, { exploration: SEARCH, gain, complexity })
  client.readFindingsPanel.mockResolvedValue(panelOf({
    explorations: [SEARCH, "shop/explorations/old"], exploration: SEARCH, explored: shownSection(rated("1", "Merge parsers", "high", "small"), rated("2", "Drop cache", "high", "high"), rated("3", "Rename", null, null)),
  }))
  renderView()
  expect(await screen.findByRole("list", { name: "High gain findings" })).toHaveTextContent(/Merge parsers.*Drop cache/)
  expect(screen.getByRole("list", { name: "Not rated findings" })).toHaveTextContent("Rename")
  expect(screen.getByRole("button", { name: "1 Quick" })).toBeInTheDocument()
  fireEvent.click(screen.getByRole("button", { name: "Exploration" }))
  fireEvent.click(screen.getByRole("option", { name: "old" }))
  await vi.waitFor(() => expect(client.readFindingsPanel).toHaveBeenLastCalledWith("/git/shop", { sessions: OWN_IDS, exploration: "shop/explorations/old", open: ["medium"] }))
})

it("lists per category what became of its findings once opened", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({ categories: [{ category: "naming", reported: 9, fixed: 1, dismissed: 6, notReal: 2 }] }))
  renderView()
  fireEvent.click(await screen.findByRole("button", { name: "Track record" }))
  expect(screen.getByRole("row", { name: "naming 9 1 6 2" })).toBeInTheDocument()
})

it("points to /explore when the repository has no finding at all", async () => {
  client.readFindingsPanel.mockResolvedValue(panelOf({ scope: "repository" }))
  renderView()
  expect(await screen.findByText(/No findings yet/)).toBeInTheDocument()
})

it("reads nothing while it cannot be seen", () => {
  render(<FindingsOverview isShown={false} shownPath={null} onOpen={vi.fn()} />, { wrapper: UndoDeleteProvider })
  expect(client.readFindingsPanel).not.toHaveBeenCalled()
})

it("shows a finding's page with its evidence, which opens in the thread's panel", async () => {
  client.readFindingDetails.mockResolvedValue([details(head("1", "Lock leaks", { sightings: 3 }), {
    problem: "The lock stays.", task: "task-9", plan: "plan-4", evidence: [{ file: "src/lock.ts", line: 12 }, { command: "shop unlock", input: "key 7", output: "still locked" }],
  })])
  frontThread.set({ threadId: "thread-1", repo: "/git/shop", insert: vi.fn(), openFile })
  render(<FindingPage onReopened={vi.fn()} isShown repo="/git/shop/src" exploration={REPORTED} id="finding-1" closedReason="" onDismissed={vi.fn()} />, { wrapper: UndoDeleteProvider })
  expect(await screen.findByText("The lock stays.")).toBeInTheDocument()
  expect(client.readFindingDetails).toHaveBeenCalledWith("/git/shop/src", [{ exploration: REPORTED, id: "finding-1" }])
  expect(screen.getByRole("region", { name: "Input" })).toHaveTextContent("key 7")
  expect(screen.getByRole("region", { name: "Output" })).toHaveTextContent("still locked")
  expect(screen.getByText("plan-4 / task-9")).toBeInTheDocument()
  expect(screen.getByText(/seen 3 times/)).toBeInTheDocument()
  await vi.waitFor(() => {
    fireEvent.click(screen.getByRole("button", { name: "src/lock.ts:12" }))
    expect(openFile).toHaveBeenLastCalledWith("/git/shop/src/lock.ts", 12)
  })
})

it("leads with the explanation, the recommended solution first, and folds the report away", async () => {
  client.readFindingDetails.mockResolvedValue([details(head("1", "Lost save"), { problem: "Raw words.", explanationState: "explained", explanation: EXPLANATION })])
  render(<FindingPage onReopened={vi.fn()} isShown repo="/git/shop" exploration={REPORTED} id="finding-1" closedReason="" onDismissed={vi.fn()} />, { wrapper: UndoDeleteProvider })
  const [first, second] = within(await screen.findByRole("region", { name: "Solutions" })).getAllByRole("listitem")
  expect(first).toHaveTextContent(/Compare versions.*recommended.*It needs no lock/)
  expect(second).not.toHaveTextContent("recommended")
  expect(screen.queryByText("Raw words.")).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "As reported" }))
  expect(screen.getByText("Raw words.")).toBeInTheDocument()
})
