// Point and comment on an agent's answer (`PassageComments` in `ThreadView`): a comment is staged on the composer with its
// passage and goes out with the next message, a question goes to `/btw`; only a passage within one answer counts.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { ChatContainer } from "@/features/chat/ChatContainer"
import { composerEditor, sendText } from "@/components/ui/__tests__/composerDriver"
import type { ThreadItem } from "@/lib/client"
import { readAnswerPassage } from "@/features/conversation/answerPassage"
import { ThreadView } from "@/features/pi/ThreadView"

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
  sendToThread: (_threadId: string, ...message: unknown[]) => send(...message),
}))
vi.mock("@/features/threads/threadLists", () => ({ useHarnesses: () => [] }))
vi.mock("@/features/threads/useThreadSecrets", () => ({
  useThreadSecrets: () => ({ requests: [], error: null, answer: async () => {}, decline: async () => {} }),
}))

const send = vi.hoisted(() => vi.fn(async (..._message: unknown[]) => {}))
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
  return { useThreadSelector: (_threadId: string, select: (current: typeof state) => unknown) => select(state), useThreadActions: () => actions }
})

const BOUNDS = { left: 10, top: 10, bottom: 20, right: 60, width: 50, height: 10, x: 10, y: 10, toJSON: () => ({}) } as DOMRect

/** Select from the start of `from` to the end of `to`, as a drag does. */
function select(from: HTMLElement, to = from) {
  const range = document.createRange()
  range.setStart(from, 0)
  range.setEnd(to, to.childNodes.length)
  range.getClientRects = () => [BOUNDS] as unknown as DOMRectList
  const selection = window.getSelection()!
  selection.removeAllRanges()
  selection.addRange(range)
  // The browser hands out the same range; jsdom does too, so its rects stay stubbed
  fireEvent(document, new Event("selectionchange"))
  fireEvent.pointerUp(to)
}

const bubble = () => screen.queryByRole("button", { name: "Comment on selection" })
const answerLine = () => screen.getByText("They jump far.")
const field = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Comment or question" })

function openCard(note: string) {
  select(answerLine())
  fireEvent.click(bubble()!)
  fireEvent.change(field(), { target: { value: note } })
}

describe("point and comment", () => {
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

  it("collects comments on the composer and sends them with their passages in one message", async () => {
    render(<ThreadView threadId="collect" cwd="/work" />)
    openCard("how far?")
    fireEvent.keyDown(field(), { key: "Enter" })
    expect(screen.queryByRole("dialog")).toBeNull()
    openCard("cite this")
    fireEvent.click(screen.getByRole("button", { name: "Comment" }))
    expect(screen.getByRole("button", { name: "Edit how far?" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Edit cite this" })).toBeInTheDocument()

    expect(send).not.toHaveBeenCalled()
    sendText(composerEditor(), "Please revise")
    const passage = "About this passage of your reply:\n\n> They jump far."
    await waitFor(() => expect(send).toHaveBeenCalledWith(`Please revise\n\nhow far?\n\n${passage}\n\ncite this\n\n${passage}`, [], "prompt"))
    expect(screen.queryByRole("button", { name: "Edit how far?" })).toBeNull()
  })

  it.each(["/btw is this right?", "!= should be =="])("sends the lone comment %s, which starts like a command, as a message", async (note) => {
    const onSideQuestion = vi.fn(async () => {})
    render(<ThreadView threadId="slash" cwd="/work" onSideQuestion={onSideQuestion} />)
    openCard(note)
    fireEvent.keyDown(field(), { key: "Enter" })
    sendText(composerEditor(), "")
    await waitFor(() => expect(send).toHaveBeenCalledWith(`About this passage of your reply:\n\n> They jump far.\n\n${note}`, [], "prompt"))
    expect(onSideQuestion).not.toHaveBeenCalled()
  })

  it("asks a side question with the passage, and keeps the question when it was refused", async () => {
    const onSideQuestion = vi.fn(async () => {}).mockRejectedValueOnce(new Error("engine is away"))
    render(<ThreadView threadId="ask" cwd="/work" onSideQuestion={onSideQuestion} />)
    openCard("why?")
    fireEvent.click(screen.getByRole("button", { name: "Ask" }))
    await screen.findByText(/engine is away/)
    expect(field().value).toBe("why?")
    await act(async () => { fireEvent.keyDown(field(), { key: "Enter", ctrlKey: true }) })
    expect(onSideQuestion).toHaveBeenLastCalledWith("/btw why?\n\nAbout this passage of your reply:\n\n> They jump far.", [])
    expect(screen.queryByRole("dialog")).toBeNull()
    expect(send).not.toHaveBeenCalled()
  })

  it("keeps the line breaks and indentation of selected code", () => {
    const { container } = render(<ThreadView threadId="code" cwd="/work" />)
    select(container.querySelector<HTMLElement>('[data-role="answer"] pre')!)
    expect(readAnswerPassage(container)?.text).toBe("```python\ndef jump():\n    return 3\n```")
  })

  it("keeps what was typed and a refused question while another tab is in front", async () => {
    const asked = Promise.withResolvers<void>()
    const inTab = (isActive: boolean) => (
      <TabContext.Provider value={{ tab: { id: "t" }, isActive } as unknown as TabContextValue}>
        <ThreadView threadId="tabs" cwd="/work" onSideQuestion={() => asked.promise} />
      </TabContext.Provider>
    )
    const { rerender } = render(inTab(true))
    openCard("why?")
    rerender(inTab(false))
    expect(screen.queryByRole("dialog")).toBeNull()
    fireEvent.pointerDown(document.body)
    rerender(inTab(true))
    expect(field().value).toBe("why?")

    fireEvent.click(screen.getByRole("button", { name: "Ask" }))
    rerender(inTab(false))
    await act(async () => asked.reject(new Error("engine is away")))
    rerender(inTab(true))
    expect(screen.getByText(/engine is away/)).toBeInTheDocument()
    expect(field().value).toBe("why?")
  })

  it("takes a triple click on an answer's last paragraph, whose range ends after the answer", () => {
    const { container } = render(<ThreadView threadId="triple" cwd="/work" />)
    const range = document.createRange()
    range.setStart(answerLine().firstChild!, 0)
    const after = document.createElement("p")
    answerLine().closest('[data-role="answer"]')!.after(after)
    range.setEnd(after, 0)
    range.getClientRects = () => [BOUNDS] as unknown as DOMRectList
    window.getSelection()!.removeAllRanges()
    window.getSelection()!.addRange(range)
    expect(readAnswerPassage(container)?.text).toContain("They jump far.")
    after.textContent = "beyond"
    range.setEnd(after, 1)
    expect(readAnswerPassage(container)).toBeNull()
  })

  it("stages a plain chat's comment under its draft and offers no question there", () => {
    const messages = [{ role: "user" as const, content: "Frogs?" }, { role: "assistant" as const, content: "They jump far." }]
    render(<ChatContainer chatId="c1" draftKey="chat:frogs" messages={messages} isStreaming={false} onSend={() => {}} onCancel={() => {}} />)
    openCard("how far?")
    expect(screen.queryByRole("button", { name: "Ask" })).toBeNull()
    fireEvent.keyDown(field(), { key: "Enter" })
    expect(screen.getByRole("button", { name: "Edit how far?" })).toBeInTheDocument()
    expect(localStorage.getItem("gigachad:chips:chat:frogs")).toContain("They jump far.")
  })

  it("offers no question where the view has no side questions", () => {
    render(<ThreadView threadId="none" cwd="/work" />)
    openCard("why?")
    expect(screen.queryByRole("button", { name: "Ask" })).toBeNull()
  })

  it("ignores a prompt and a selection reaching beyond one answer", () => {
    render(<ThreadView threadId="beyond" cwd="/work" />)
    const prompt = screen.getAllByText("Tell me about frogs").find((element) => element.closest('[data-role="question"]'))!
    select(prompt)
    expect(bubble()).toBeNull()
    select(prompt, answerLine())
    expect(bubble()).toBeNull()
    select(answerLine())
    expect(bubble()).not.toBeNull()
  })

  it("closes on a press beside it only while nothing is typed", () => {
    render(<ThreadView threadId="press" cwd="/work" />)
    openCard("half a thought")
    fireEvent.pointerDown(document.body)
    expect(field().value).toBe("half a thought")
    fireEvent.change(field(), { target: { value: "" } })
    fireEvent.pointerDown(document.body)
    expect(screen.queryByRole("dialog")).toBeNull()
  })
})
