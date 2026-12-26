// Comments and questions on an agent's answer (`Passages` in `ThreadView`): comments wait above the composer and go out with the
// next message, a question is answered in its card by a fork; only a passage within one answer counts.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { ChatContainer } from "@/features/chat/ChatContainer"
import { composerEditor, sendText } from "@/components/ui/__tests__/composerDriver"
import type { ThreadItem } from "@/lib/client"
import { addComment } from "@/components/content/passages/commentStore"
import { anchorAt } from "@/components/content/passages/passage"
import { piDraftKey } from "@/features/pi/composerInput"
import { REPLY, readAnswerPassage } from "@/features/conversation/answerPassage"
import { ThreadView } from "@/features/pi/ThreadView"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

vi.mock("@/features/chat/useEnabledTools", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/features/editor/FilePanel", () => ({ useOpenFile: () => () => {} }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchPiFiles: vi.fn(async () => []),
  fetchThreadCommands: vi.fn(async () => []),
  sendToThread: (threadId: string, ...message: unknown[]) => threadId === "fork" ? sendToFork(...message) : send(...message),
  postSideQuestion: async () => ({ threadId: "fork" }),
  deleteThread: (threadId: string) => removed(threadId),
}))
vi.mock("@/features/threads/threadLists", () => ({ useHarnesses: () => [] }))
vi.mock("@/features/threads/useThreadSecrets", () => ({
  useThreadSecrets: () => ({ requests: [], error: null, answer: async () => {}, decline: async () => {} }),
}))

const send = vi.hoisted(() => vi.fn(async (..._message: unknown[]) => {}))
const sendToFork = vi.hoisted(() => vi.fn(async (..._message: unknown[]) => {}))
const removed = vi.hoisted(() => vi.fn(async (_threadId: string) => {}))
const ITEMS = vi.hoisted(() => [
  { kind: "user", itemId: "u1", text: "Tell me about frogs", images: [], contextLabels: [] },
  { kind: "assistant", itemId: "a1", text: "Frogs are **green**.\n\nThey jump far.\n\n```python\ndef jump():\n    return 3\n```" },
])
vi.mock("@/features/threads/useThread", () => {
  const actions = { interrupt: async () => ({ returned: [], error: null }), setModel: async () => {}, command: async () => {} }
  const state = {
    summary: null,
    thread: { transcript: { items: ITEMS as unknown as ThreadItem[], streaming: null, status: "idle", dialog: null }, contextUsage: null, statusLines: {}, pending: [] },
    isLoaded: true, revision: 0, connection: "open", error: null, notices: [],
  }
  return { useThreadSelector: (_threadId: string, select: (current: typeof state) => unknown) => select(state), useThreadActions: () => actions, useWholeTranscript: () => false }
})

const BOUNDS = { left: 10, top: 10, bottom: 20, right: 60, width: 50, height: 10, x: 10, y: 10, toJSON: () => ({}) } as DOMRect

// jsdom lays nothing out
Range.prototype.getClientRects = () => [BOUNDS] as unknown as DOMRectList

/** Select from the start of `from` to the end of `to`, as a drag does. */
function select(from: HTMLElement, to = from) {
  const range = document.createRange()
  range.setStart(from, 0)
  range.setEnd(to, to.childNodes.length)
  const selection = window.getSelection()!
  selection.removeAllRanges()
  selection.addRange(range)
  fireEvent(document, new Event("selectionchange"))
  fireEvent.pointerUp(to)
}

const action = (name: "Ask" | "Comment") => screen.queryByRole("button", { name: `${name} ${name === "Ask" ? "about" : "on"} selection` })
const answerLine = () => screen.getByText("They jump far.")
const field = (name = "Comment") => screen.getByRole<HTMLTextAreaElement>("textbox", { name })
const tray = () => screen.queryByRole("region", { name: "Comments" })

function comment(note: string) {
  select(answerLine())
  fireEvent.click(action("Comment")!)
  fireEvent.change(field(), { target: { value: note } })
  fireEvent.keyDown(field(), { key: "Enter" })
}

describe("comments on an answer", () => {
  beforeEach(() => {
    const stored = new Map<string, string>()
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => { stored.set(key, value) },
      removeItem: (key: string) => { stored.delete(key) },
    })
  })
  afterEach(() => {
    window.getSelection()?.removeAllRanges()
    cleanup()
    vi.clearAllMocks()
    vi.unstubAllGlobals()
  })

  it("collects them above the composer and sends them with the next message", async () => {
    render(<ThreadView threadId="collect" cwd="/work" />)
    comment("how far?")
    comment("all of them?")
    expect(tray()).toHaveTextContent("2 comments")
    sendText(composerEditor(), "Please fix")
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1))
    const message = String(send.mock.calls[0][0])
    expect(message).toMatch(/^Please fix\n\nComments on your reply:/)
    expect(message.match(/> They jump far\./g)).toHaveLength(2)
    expect(message).toContain("how far?")
    await waitFor(() => expect(tray()).toBeNull())
  })

  it.each([
    ["marks one made on a reply", REPLY, true],
    ["leaves one made on a plan unmarked where a reply has the same words", { key: "specification-2", name: "the specification", isReadable: true }, false],
  ])("%s", async (_case, document, isMarked) => {
    const threadId = `marks-${document.key}`
    addComment(piDraftKey(threadId), { document, text: "They jump far.", lines: null, anchor: anchorAt("They jump far.", 0, 14), note: "how far?" })
    render(<ThreadView threadId={threadId} cwd="/work" />)
    expect(tray()).toHaveTextContent("1 comment")
    await new Promise((resolve) => setTimeout(resolve, 400)) // the search for the passage runs after the text settled
    fireEvent.click(answerLine(), { clientX: 20, clientY: 15 })
    expect(screen.queryByRole("textbox", { name: "Comment" }) !== null).toBe(isMarked)
  })

  it("keeps them when the send fails", async () => {
    send.mockRejectedValueOnce(new Error("engine is away"))
    render(<ThreadView threadId="fails" cwd="/work" />)
    comment("how far?")
    sendText(composerEditor(), "Please fix")
    expect(await screen.findByText(/engine is away/)).toBeInTheDocument()
    await waitFor(() => expect(tray()).toHaveTextContent("1 comment"))
  })

  it("keeps a typed note on a press beside it, and drops the card without one", () => {
    render(<ThreadView threadId="press" cwd="/work" />)
    select(answerLine())
    fireEvent.click(action("Comment")!)
    fireEvent.pointerDown(document.body)
    expect(screen.queryByRole("dialog")).toBeNull()
    expect(tray()).toBeNull()
    select(answerLine())
    fireEvent.click(action("Comment")!)
    fireEvent.change(field(), { target: { value: "half a thought" } })
    fireEvent.pointerDown(document.body)
    expect(tray()).toHaveTextContent("1 comment")
  })

  it("keeps what is typed while its tab is in the background", () => {
    const inTab = (isActive: boolean) => <TabContext value={{ tab: { id: "t" }, isActive } as unknown as TabContextValue}><ThreadView threadId="background" cwd="/work" /></TabContext>
    const { rerender } = render(inTab(true))
    select(answerLine())
    fireEvent.click(action("Comment")!)
    fireEvent.change(field(), { target: { value: "why?" } })
    rerender(inTab(false))
    expect(screen.queryByRole("dialog")).toBeNull()
    rerender(inTab(true))
    expect(field().value).toBe("why?")
  })

  it("asks a fork about the passage and deletes it with the card", async () => {
    render(<ThreadView threadId="ask" cwd="/work" />)
    select(answerLine())
    fireEvent.click(action("Ask")!)
    fireEvent.change(field("Question"), { target: { value: "why?" } })
    fireEvent.keyDown(field("Question"), { key: "Enter" })
    await waitFor(() => expect(sendToFork).toHaveBeenCalledTimes(1))
    expect(String(sendToFork.mock.calls[0][0])).toMatch(/They jump far\.[\s\S]*why\?/)
    expect(send).not.toHaveBeenCalled()
    fireEvent.keyDown(field("Question"), { key: "Escape" })
    await waitFor(() => expect(removed).toHaveBeenCalledWith("fork"))
  })

  it("offers a plain chat comments only, kept under its draft", () => {
    const messages = [{ role: "user" as const, content: "Frogs?" }, { role: "assistant" as const, content: "They jump far." }]
    render(<ChatContainer chatId="c1" draftKey="chat:frogs" messages={messages} isStreaming={false} onSend={() => {}} onCancel={() => {}} />)
    select(answerLine())
    expect(action("Ask")).toBeNull()
    comment("how far?")
    expect(localStorage.getItem("gigachad:comments:chat:frogs")).toContain("how far?")
  })

  it("takes a triple click on an answer's last paragraph, whose range ends after the answer", () => {
    render(<ThreadView threadId="triple" cwd="/work" />)
    const range = document.createRange()
    range.setStart(answerLine().firstChild!, 0)
    const after = document.createElement("p")
    answerLine().closest('[data-role="answer"]')!.after(after)
    range.setEnd(after, 0)
    window.getSelection()!.removeAllRanges()
    window.getSelection()!.addRange(range)
    expect(readAnswerPassage(range)?.text).toContain("They jump far.")
    after.textContent = "beyond"
    range.setEnd(after, 1)
    expect(readAnswerPassage(range)).toBeNull()
  })

  it("ignores a prompt and a selection reaching beyond one answer", () => {
    render(<ThreadView threadId="beyond" cwd="/work" />)
    const prompt = screen.getAllByText("Tell me about frogs").find((element) => element.closest('[data-role="question"]'))!
    select(prompt)
    expect(action("Comment")).toBeNull()
    select(prompt, answerLine())
    expect(action("Comment")).toBeNull()
    select(answerLine())
    expect(action("Comment")).not.toBeNull()
  })
})
