// Tests of the top bar's Factory button: it opens the file panel on the Factory tab, opening a brainstorm first when the session has none.
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { callFactory, fetchPiSessions, openPiSession, type PiSessionInfo } from "@/lib/backend/api"
import { FilePanelProvider, FilePanelSlot, PinnedPanel } from "@/features/editor/FilePanel"
import { MessageCircleQuestion } from "lucide-react"
import { AgentWindowContext } from "../agentWindow"
import { PiTab } from "../PiTab"
import { EMPTY_TRANSCRIPT } from "../transcript"

vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabId: () => "tab-1" }))
vi.mock("@/lib/backend/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/backend/api")>(),
  fetchPiFiles: vi.fn(async () => []),
  fetchPiSessions: vi.fn(),
  fetchPiSessionEntries: vi.fn(async () => ({ entries: [], leafId: null })),
  fetchPiCatalog: vi.fn(async () => ({ installed: true, online: true, gateway: "", provider_id: "", error: null, providers: [] })),
  openPiSession: vi.fn(),
  callFactory: vi.fn(),
}))
vi.mock("../sessionStore", () => ({
  refreshPiSessions: vi.fn(),
  usePiSessionStatus: () => ({ running: false, waiting: false, unread: false, failed: false }),
  usePiRepositories: () => [],
}))
vi.mock("../piSocket", async (importOriginal) => ({ ...await importOriginal<typeof import("../piSocket")>(), observePiSocket: () => () => {} }))
vi.mock("../PiTranscript", () => ({ PiTranscript: () => null }))
vi.mock("../FactorySidebar", async () => {
  const { PinnedPanel: Pinned } = await import("@/features/editor/FilePanel")
  const { Factory } = await import("lucide-react")
  return { FactorySidebar: ({ revealKey }: { revealKey: string | null }) => <Pinned id="factory" label="Factory" icon={Factory} order={1} revealKey={revealKey}>factory body</Pinned> }
})
const NO_WIDGETS = {}
vi.mock("../usePiSession", () => ({
  usePiTranscript: (_id: string, select = (t: unknown) => t) => select(EMPTY_TRANSCRIPT),
  usePiSession: () => ({
    transcript: EMPTY_TRANSCRIPT, status: { kind: "ready" }, state: { model: null, thinkingLevel: "medium", isStreaming: false, sessionId: "s1", sessionFile: "/sessions/s1.jsonl" },
    btw: { threads: [], followUp: () => {}, cancel: () => {}, dismiss: () => {} }, commands: [], dialogs: [], notices: [], statusLines: {}, widgets: NO_WIDGETS,
    inspectSubagent: vi.fn(), editorText: null, models: [], thinkingLevels: [], stats: null,
    send: async () => {}, abort: async () => [], runBash: async () => {}, compact: async () => {}, setModel: async () => {}, setThinking: async () => {},
    answerDialog: () => {}, notify: () => {},
  }),
}))
vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })

const EMPTY_LIST = { waves: [], orchestrators: [], plans: [], tree: { header: { active: 0, cost: 0, perTask: { window: { kind: "all" }, plans: 0, tasks: 0, cost: null, allInCost: null, time: null, throughput: null } }, now: [], plans: [], history: [], unknown: [] }, agents: { rows: [], window: { kind: "all" }, foot: [], totals: [] } }
const SESSION: PiSessionInfo = {
  sessionId: "s1", sessionPath: "/sessions/s1.jsonl", cwd: "/home/u/git/repo", machine: "local", createdAt: "", modifiedAt: "",
  firstMessage: "", messageCount: 0, tokens: 0, live: null, pinned: false, archived: false,
}
const MODEL_PROPS = { models: null, onProvidersChange: async () => {}, onDefaultsChange: async () => {}, placement: "below" as const }

function renderTab(waves: object) {
  vi.mocked(callFactory).mockImplementation((async (action: string) => (action === "waves.list" ? waves : {})) as typeof callFactory)
  vi.mocked(fetchPiSessions).mockResolvedValue([SESSION])
  vi.mocked(openPiSession).mockResolvedValue(SESSION)
  const brainstormSlot = document.body.appendChild(document.createElement("div"))
  const slots = { thinking: null, model: null, usage: null, brainstorm: brainstormSlot }
  render(
    <AgentWindowContext.Provider value={vi.fn()}>
      <FilePanelProvider>
        <PinnedPanel id="btw" label="btw" icon={MessageCircleQuestion} order={0}>btw body</PinnedPanel>
        <PiTab view={{ repo: "repo", sessionId: "s1" }} onViewChange={vi.fn()} modelProps={MODEL_PROPS} slots={slots} />
        <FilePanelSlot />
      </FilePanelProvider>
    </AgentWindowContext.Provider>,
  )
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  document.body.replaceChildren()
})

describe("Factory top bar button", () => {
  it("opens the collapsed panel on the Factory tab", async () => {
    renderTab({ ...EMPTY_LIST, brainstorm: { ...ANSWER_SAMPLES["waves.list"].brainstorm, repo: "/home/u/git/repo", store: "s" } })
    fireEvent.click(await screen.findByRole("button", { name: "Close file panel" }))
    expect(screen.queryByRole("button", { name: "Close file panel" })).toBeNull()

    fireEvent.click(await screen.findByRole("button", { name: "Factory" }))

    expect(await screen.findByRole("region", { name: "Factory" })).toBeVisible()
    expect(vi.mocked(callFactory).mock.calls.map(([action]) => action)).not.toContain("brainstorm.open")
  })

  it("opens the session's brainstorm first when it has none", async () => {
    renderTab({ ...EMPTY_LIST, brainstorm: null })
    const button = await screen.findByRole("button", { name: "Factory" })
    // Only a read that answered without a brainstorm says the session has none
    await waitFor(() => expect(callFactory).toHaveBeenCalledWith("waves.list", { origin: "s1" }))
    await new Promise((resolve) => setTimeout(resolve, 0))
    fireEvent.click(button)

    await waitFor(() => expect(callFactory).toHaveBeenCalledWith("brainstorm.open", { repo: "/home/u/git/repo" }, { origin: "s1" }))
  })
})
