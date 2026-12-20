import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, render, screen, waitFor } from "@testing-library/react"
import { composerEditor, draftText, sendText as sendComposerText } from "@/components/ui/__tests__/composerDriver"
import { registerItemRenderer } from "@/features/threads/renderers"
import type { ThreadItem, Transcript } from "@/features/threads/types"
import { ThreadView } from "../ThreadView"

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
  fetchThreadCommands: vi.fn(async () => []),
}))
vi.mock("@/features/threads/threadLists", () => ({ useHarnesses: () => [] }))
vi.mock("@/features/threads/useThreadSecrets", () => ({
  useThreadSecrets: () => ({ requests: [], error: null, answer: async () => {}, decline: async () => {} }),
}))

const fake = vi.hoisted(() => ({ items: [] as unknown[], send: vi.fn(async () => {}) }))
vi.mock("@/features/threads/useThread", () => ({
  useThread: () => {
    const transcript: Transcript = { items: fake.items as ThreadItem[], streaming: null, status: "idle", dialog: null }
    return {
      summary: null,
      transcript,
      contextUsage: null,
      isLoaded: true,
      connection: { kind: "open" },
      error: null,
      actions: { send: fake.send, interrupt: async () => {}, setModel: async () => {}, command: async () => {} },
    }
  },
}))

const PDF_LEAD = "Text: /work/pdf/.text/paper.txt"

function sendText(text: string) {
  sendComposerText(composerEditor(), text)
}

describe("ThreadView", () => {
  beforeEach(() => {
    fake.items = []
    const stored = new Map<string, string>()
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => { stored.set(key, value) },
      removeItem: (key: string) => { stored.delete(key) },
    })
  })
  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
    vi.unstubAllGlobals()
  })

  it("renders the thread's items as message and tool rows", () => {
    fake.items = [
      { kind: "user", itemId: "u1", text: "Summarize the paper", images: [], contextLabels: [] },
      { kind: "toolCall", itemId: "c1", callId: "c1", toolName: "read", args: { path: "paper.txt" }, result: { content: "text", isError: false, images: [] } },
      { kind: "assistant", itemId: "a1", text: "The paper studies frogs." },
    ]
    render(<ThreadView threadId="t1" cwd="/work/pdf" />)

    expect(screen.getAllByText("Summarize the paper").length).toBeGreaterThan(0)
    expect(screen.getByText("The paper studies frogs.")).toBeTruthy()
    expect(screen.getByText(/paper\.txt/)).toBeTruthy()
  })

  it("renders a harness item through its registered item renderer", () => {
    registerItemRenderer({ harness: "pi", type: "custom/test-card" }, (item) => <p>Card {String((item.payload as { title: string }).title)}</p>)
    fake.items = [
      { kind: "user", itemId: "u1", text: "Hi", images: [], contextLabels: [] },
      { kind: "harness", itemId: "h1", harness: "pi", type: "custom/test-card", payload: { title: "frogs" } },
    ]
    render(<ThreadView threadId="t1" cwd="/work/pdf" />)

    expect(screen.getByText("Card frogs")).toBeTruthy()
  })

  it("leads the first send with `lead` only", async () => {
    const onLeadSent = vi.fn()
    render(<ThreadView threadId="t1" cwd="/work/pdf" lead={PDF_LEAD} onLeadSent={onLeadSent} />)

    sendText("summarize the paper")
    await waitFor(() => expect(fake.send).toHaveBeenCalledWith(`${PDF_LEAD}\n\nsummarize the paper`, [], "prompt"))
    expect(onLeadSent).toHaveBeenCalledOnce()

    // The owner has not cleared `lead` yet: the next send still goes without it
    sendText("and the method?")
    await waitFor(() => expect(fake.send).toHaveBeenLastCalledWith("and the method?", [], "prompt"))
    expect(onLeadSent).toHaveBeenCalledOnce()
  })

  it("puts an insertion into the composer", async () => {
    const onInserted = vi.fn()
    render(<ThreadView threadId="t1" cwd="/work/pdf" insertion={{ id: 1, text: "> a quoted line" }} onInserted={onInserted} />)

    await waitFor(() => expect(onInserted).toHaveBeenCalledOnce())
    expect(draftText(composerEditor())).toBe("> a quoted line")
  })
})
