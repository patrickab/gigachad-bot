// Regression tests of the Pi composer's CodeMirror editor inside a session view (`PiSessionView`, the Pi tab's body):
// queueing and abort reach the session, insertions and an opened picker focus the draft, and keys typed in the draft
// reach neither the transcript's search keys nor the app's click hints. Only the session's socket hooks are faked.
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, screen, waitFor } from "@testing-library/react"
import { installClickHints } from "@gigachad/chat-ui/hints"
import { composerEditor, draftText, pressKey, sendText, typeInto } from "@/components/ui/__tests__/composerDriver"
import { PiSessionView } from "../PiTab"
import type { PiInsertion } from "../PiComposer"
import { clearPiSearchHit, focusPiSearchHit } from "../searchFocus"
import { EMPTY_TRANSCRIPT, type Transcript } from "../transcript"
import type { AgentMessage, ExtensionDialog } from "../types"

vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/features/editor/FilePanel", () => ({ useOpenFile: () => () => {} }))
vi.mock("@/lib/backend/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/backend/api")>(),
  fetchPiFiles: vi.fn(async () => []),
  fetchPiSessionEntries: vi.fn(async () => ({ entries: [], leafId: null })),
  fetchPiSessionMatches: () => Promise.reject(new Error("offline")),
  callFactory: vi.fn(async () => ({ waves: [], orchestrators: [], plans: [], tree: { header: { active: 0, cost: 0, perTask: { window: { kind: "all" }, plans: 0, tasks: 0, cost: null, allInCost: null, time: null, throughput: null } }, now: [], plans: [], history: [], unknown: [] }, agents: { rows: [], window: { kind: "all" }, foot: [], totals: [] } })),
}))
vi.mock("../sessionStore", () => ({
  refreshPiSessions: vi.fn(),
  usePiSessionStatus: () => ({ running: false, waiting: false, unread: false, failed: false }),
}))
vi.mock("../piSocket", async (importOriginal) => ({ ...await importOriginal<typeof import("../piSocket")>(), observePiSocket: () => () => {} }))

/** What the session's socket holds; each case sets the parts it is about. Stable identities, like the real hook. */
const live = vi.hoisted(() => ({
  transcript: null as Transcript | null,
  dialogs: [] as ExtensionDialog[],
  send: vi.fn(async () => true),
  abort: vi.fn(async (): Promise<string[]> => []),
}))
const NO_WIDGETS = {}
vi.mock("../usePiSession", () => ({
  usePiTranscript: (_id: string, select = (transcript: unknown) => transcript) => select(live.transcript ?? EMPTY_TRANSCRIPT),
  usePiSession: () => ({
    transcript: live.transcript ?? EMPTY_TRANSCRIPT,
    status: { kind: "ready" },
    state: { model: null, thinkingLevel: "medium", isStreaming: false, sessionId: "s1", sessionFile: "/sessions/s1.jsonl" },
    btw: { threads: [], followUp: () => {}, cancel: () => {}, dismiss: () => {} }, commands: [], dialogs: live.dialogs, notices: [], statusLines: {}, widgets: NO_WIDGETS,
    inspectSubagent: () => {}, editorText: null, models: [], thinkingLevels: [], stats: null,
    send: live.send, abort: live.abort, runBash: async () => {}, compact: async () => {}, setModel: async () => {}, setThinking: async () => {},
    answerDialog: () => {}, notify: () => {},
  }),
}))

const TURNS: AgentMessage[] = [
  { role: "user", content: "find the needle", timestamp: 0 },
  { role: "assistant", content: [{ type: "text", text: "needle here, needle there" }], provider: "anthropic", model: "claude", stopReason: "stop", timestamp: 1 },
]

function transcriptOf(running: boolean): Transcript {
  return { ...EMPTY_TRANSCRIPT, messages: TURNS, entryIds: ["e0", "e1"], running }
}

function renderSession({ running = false, insertion = null as PiInsertion | null } = {}) {
  live.transcript = transcriptOf(running)
  const element = (props: { insertion: PiInsertion | null }) => (
    <PiSessionView sessionId="s1" cwd="/home/u/git/repo" files={{ repo: "repo" }} renderHeader={() => null} insertion={props.insertion} />
  )
  const view = render(element({ insertion }))
  const rerender = (props: { insertion: PiInsertion | null }) => view.rerender(element(props))
  return { draft: composerEditor(), rerender }
}

// jsdom lacks `isContentEditable`, which every shortcut's text-field check reads; browsers set it on the editor's content
beforeAll(() => {
  Object.defineProperty(HTMLElement.prototype, "isContentEditable", {
    configurable: true,
    get(this: HTMLElement) { return this.closest("[contenteditable='true']") !== null },
  })
})
afterAll(() => { Reflect.deleteProperty(HTMLElement.prototype, "isContentEditable") })

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
  live.dialogs = []
  live.send.mockClear()
  live.abort.mockReset().mockResolvedValue([])
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("Pi session composer while a run streams", () => {
  it("sends Ctrl+Enter to the session as steering and Alt+Enter as a follow-up", async () => {
    const { draft } = renderSession({ running: true })

    sendText(draft, "look at the tests")
    await waitFor(() => expect(live.send).toHaveBeenLastCalledWith("look at the tests", [], "steer"))
    sendText(draft, "then summarize", { altKey: true })
    await waitFor(() => expect(live.send).toHaveBeenLastCalledWith("then summarize", [], "followUp"))
    expect(draftText(draft)).toBe("")
  })

  it("aborts the session's run on Escape and puts its queued messages before the draft", async () => {
    live.abort.mockResolvedValue(["queued steer", "queued follow-up"])
    const { draft } = renderSession({ running: true })
    draft.focus()
    typeInto(draft, "draft")

    await act(async () => { pressKey(draft, "Escape") })

    expect(live.abort).toHaveBeenCalledOnce()
    await waitFor(() => expect(draftText(draft)).toBe("queued steer\n\nqueued follow-up\n\ndraft"))
  })
})

describe("Pi session composer focus", () => {
  it("focuses the draft for an insertion", async () => {
    const { draft, rerender } = renderSession()
    expect(draft).not.toHaveFocus()

    rerender({ insertion: { id: 1, text: "notes.md:3\n> quoted" } })

    await waitFor(() => expect(draftText(draft)).toBe("notes.md:3\n> quoted"))
    expect(draft).toHaveFocus()
  })

  it("focuses the draft when an extension opens a picker", () => {
    const { draft, rerender } = renderSession()
    expect(draft).not.toHaveFocus()

    live.dialogs = [{ id: "d1", method: "select", title: "Pick a branch", options: ["main", "dev"] }]
    rerender({ insertion: null })

    expect(screen.getByRole("listbox", { name: "Pick a branch" })).toBeInTheDocument()
    expect(draft).toHaveFocus()
  })
})

describe("Pi session composer key isolation", () => {
  // Highlights, scrolling and range boxes the transcript's search reads, which jsdom lacks
  const layoutCalls = { scrollIntoView: Element.prototype.scrollIntoView, scrollTo: Element.prototype.scrollTo, rangeBox: Range.prototype.getBoundingClientRect }
  beforeEach(() => {
    vi.stubGlobal("Highlight", class { ranges: Range[]; constructor(...ranges: Range[]) { this.ranges = ranges } add(range: Range) { this.ranges.push(range) } })
    Object.defineProperty(CSS, "highlights", { configurable: true, value: new Map() })
    Element.prototype.scrollIntoView = () => {}
    Element.prototype.scrollTo = () => {}
    Range.prototype.getBoundingClientRect = () => new DOMRect(0, 40, 10, 10)
  })
  afterEach(() => {
    clearPiSearchHit()
    Reflect.deleteProperty(CSS, "highlights")
    Element.prototype.scrollIntoView = layoutCalls.scrollIntoView
    Element.prototype.scrollTo = layoutCalls.scrollTo
    Range.prototype.getBoundingClientRect = layoutCalls.rangeBox
  })

  const hit = (entryId: string) => ({ entryId, ordinal: 0, quality: 1, before: "", match: "needle", after: "" })

  it("keeps Enter and Escape typed in the draft from the transcript's search hit keys", () => {
    const { draft } = renderSession()
    act(() => focusPiSearchHit("s1", "needle", hit("e0"), [hit("e0"), hit("e1")]))
    const hits = screen.getByRole("group", { name: "Search hits" })
    expect(hits).toHaveTextContent("1 / 2")
    draft.focus()
    typeInto(draft, "more")

    pressKey(draft, "Enter", { shiftKey: true })
    expect(draftText(draft)).toBe("more\n")
    expect(hits).toHaveTextContent("1 / 2")

    pressKey(draft, "Escape")
    expect(screen.getByRole("group", { name: "Search hits" })).toHaveTextContent("1 / 2")
  })

  it("leaves a typed f to the draft instead of opening the click hints", () => {
    const uninstallHints = installClickHints()
    try {
      const { draft } = renderSession()
      draft.focus()

      const isLeftToTheEditor = pressKey(draft, "f")

      expect(isLeftToTheEditor).toBe(true)
      expect(document.querySelector(".gc-hints")).toBeNull()
      expect(draft).toHaveFocus()
    } finally {
      uninstallHints()
    }
  })
})
