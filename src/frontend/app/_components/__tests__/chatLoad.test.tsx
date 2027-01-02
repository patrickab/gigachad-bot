// A saved chat until its history has arrived: nothing is sent or saved, a failed load is told and can be retried.
// Also a send that still prepares its attachments: the chat reports busy.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { composerEditor, draftText } from "@/components/ui/__tests__/composerDriver"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { TabContext } from "@/contexts/TabContext"
import { ChatContainer } from "@/features/chat/ChatContainer"
import { useStore } from "@/hooks/useStore"
import type { SSEEvent } from "@/lib/client"
import type { Attachment, Message } from "@/lib/domain/types"
import { useTabChat } from "../useTabChat"

const { branchContext, resourceHooks, settingsContext, storedChat, undoDeleteContext } = await vi.hoisted(() => import("./tabChatStubs"))
const { announceChatWrite, changeFeed } = await vi.hoisted(() => import("@/__tests__/fakeChangeFeed"))
const { loadChatHistory, saveChat, parseFiles, streamRequests } = vi.hoisted(() => ({
  loadChatHistory: vi.fn<(historyFile: string) => Promise<unknown>>(),
  saveChat: vi.fn(async () => {}),
  parseFiles: vi.fn<() => Promise<unknown>>(),
  streamRequests: [] as { user_msg: string }[],
}))

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  loadChatHistory,
  saveChat,
  parseFiles,
  writeDocument: async () => {},
  createChatStream: (request: { user_msg: string }) => {
    streamRequests.push(request)
    return {
      abort: () => {},
      async *[Symbol.asyncIterator](): AsyncGenerator<SSEEvent> {
        yield { event: "token", data: "New answer" }
        yield { event: "done", data: "" }
      },
    }
  },
}))
vi.mock("@/lib/client/streams/changes", changeFeed)
vi.mock("@/hooks/useResource", resourceHooks)
vi.mock("@/features/navigation/BranchContext", branchContext)
vi.mock("@/contexts/UndoDeleteContext", undoDeleteContext)
vi.mock("@/contexts/SettingsContext", settingsContext)
vi.mock("@/features/chat/messages/ChatMessage", () => ({
  AssistantMessageContent: ({ content }: { content: string }) => <div>{content}</div>,
  ChatMessage: ({ content }: { content: string }) => <div>{content}</div>,
}))
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))

const storedMessages: Message[] = [{ role: "user", content: "Stored question" }, { role: "assistant", content: "Stored answer" }]
const paper: Attachment = { name: "paper.pdf", mime: "application/pdf", url: "/paper.pdf", active: true }

const noop = () => {}

const tabShowing = (chatId: string) =>
  fakeTabContext({ chatId, historyFile: `${chatId}.json`, config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" } })

let tabChat: ReturnType<typeof useTabChat>

function ChatOfTab({ onTabChat }: { onTabChat: (current: ReturnType<typeof useTabChat>) => void }) {
  const current = useTabChat({ onOpenChat: noop, onOpenItem: noop })
  onTabChat(current)
  const { chat } = current.chatProps
  const messages = useStore(chat, (state) => state.messages)
  const isStreaming = useStore(chat, (state) => state.isStreaming)
  return (
    <ChatContainer
      {...current.chatProps}
      messages={messages}
      isStreaming={isStreaming}
      onSend={(text, attachments) => void current.turns.handleSend(text, attachments)}
      onCancel={noop}
      reveal={{ historyFile: null, qaIndex: null, seq: 0 }}
    />
  )
}

/** Shows the saved chat `chatId` in one tab; `openChat` puts another chat into that tab. */
function renderTab(chatId: string) {
  const onTabChat = (current: ReturnType<typeof useTabChat>) => { tabChat = current }
  const element = (shown: string) => <TabContext.Provider value={tabShowing(shown)}><ChatOfTab onTabChat={onTabChat} /></TabContext.Provider>
  const { rerender } = render(element(chatId))
  return { openChat: (other: string) => rerender(element(other)) }
}

/** Send past the composer, submit in the composer and quick save: every way to write the chat. */
async function tryToSendAndSave() {
  await act(async () => { expect(await tabChat.turns.handleSend("Too early", [])).toBe(false) })
  act(() => tabChat.chatProps.chatInputRef.current?.updateText(() => "Typed too early"))
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await act(async () => { fireEvent.keyDown(window, { key: "s", altKey: true }) })
}

function expectNothingWritten() {
  expect(streamRequests).toEqual([])
  expect(saveChat).not.toHaveBeenCalled()
}

afterEach(() => {
  vi.clearAllMocks()
  streamRequests.length = 0
})

describe("a saved chat whose history is missing", () => {
  it("sends and saves nothing while the history loads", async () => {
    const load = Promise.withResolvers<unknown>()
    loadChatHistory.mockReturnValueOnce(load.promise)
    renderTab("c1")

    await tryToSendAndSave()

    expectNothingWritten()
    await act(async () => load.resolve(storedChat(storedMessages)))
    expect(tabChat.chatProps.chat.get().messages).toEqual(storedMessages)
  })

  it("tells a failed load, sends and saves nothing, and shows the chat after a retry", async () => {
    loadChatHistory.mockRejectedValueOnce(new Error("Chat not found")).mockResolvedValueOnce(storedChat(storedMessages))
    renderTab("c1")
    expect((await screen.findByRole("alert")).textContent).toContain("Chat not found")

    await tryToSendAndSave()
    expectNothingWritten()

    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(await screen.findByText("Stored answer")).toBeTruthy()
    expect(screen.queryByRole("alert")).toBeNull()
    await act(async () => { expect(await tabChat.turns.handleSend("Now", [])).toBe(true) })
    // The question and its answer
    await waitFor(() => expect(saveChat).toHaveBeenCalledTimes(2))
  })

  it("loads a chat again that the tab left for one that failed to load", async () => {
    const chat = storedChat(storedMessages)
    loadChatHistory.mockResolvedValueOnce(chat).mockRejectedValueOnce(new Error("Chat not found")).mockResolvedValueOnce(chat)
    const { openChat } = renderTab("c1")
    await screen.findByText("Stored answer")
    openChat("c2")
    await screen.findByRole("alert")

    openChat("c1")

    expect(await screen.findByText("Stored answer")).toBeTruthy()
    expect(screen.queryByRole("alert")).toBeNull()
  })
})

describe("a saved chat another device continues", () => {
  it("shows the new turn and keeps the text being typed", async () => {
    loadChatHistory.mockResolvedValueOnce(storedChat(storedMessages))
    renderTab("c1")
    await screen.findByText("Stored answer")
    act(() => tabChat.chatProps.chatInputRef.current?.updateText(() => "Half typed"))

    loadChatHistory.mockResolvedValueOnce(storedChat([...storedMessages, { role: "user", content: "Theirs" }, { role: "assistant", content: "Their answer" }]))
    act(() => announceChatWrite("c1.json"))

    expect(await screen.findByText("Their answer")).toBeTruthy()
    expect(draftText(composerEditor())).toBe("Half typed")
  })
})

describe("a send with an attachment", () => {
  it("reports busy until the attachment is extracted, then sends the question", async () => {
    const extraction = Promise.withResolvers<unknown>()
    parseFiles.mockReturnValueOnce(extraction.promise)
    loadChatHistory.mockResolvedValueOnce(storedChat(storedMessages))
    renderTab("c1")
    await screen.findByText("Stored answer")

    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = tabChat.turns.handleSend("About the paper", [paper]) })
    await waitFor(() => expect(parseFiles).toHaveBeenCalledOnce())
    expect(tabChat.chatProps.extracting).toBe(true)
    expect(screen.getByRole("button", { name: "Extracting attachment" })).toBeTruthy()

    await act(async () => {
      extraction.resolve([])
      expect(await sent).toBe(true)
    })
    expect(tabChat.chatProps.extracting).toBe(false)
    expect(streamRequests.map((request) => request.user_msg)).toEqual([expect.stringContaining("About the paper")])
  })
})
