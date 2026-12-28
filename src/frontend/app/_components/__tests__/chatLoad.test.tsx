// A saved chat until its history has arrived: nothing is sent or saved, a failed load is told and can be retried.
// Also a send that still prepares its attachments: the chat reports busy.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { ChatContainer } from "@/features/chat/ChatContainer"
import { useStore } from "@/hooks/useStore"
import type { SSEEvent } from "@/lib/client"
import type { ChatHistory } from "@/lib/domain/histories"
import type { Attachment, Message } from "@/lib/domain/types"
import { useTabChat } from "../useTabChat"

const { loadChatHistory, saveChat, parseFiles, streamRequests, branches, undoDelete, } = vi.hoisted(() => ({
  loadChatHistory: vi.fn<(historyFile: string) => Promise<unknown>>(),
  saveChat: vi.fn(async () => {}),
  parseFiles: vi.fn<() => Promise<unknown>>(),
  streamRequests: [] as { user_msg: string }[],
  branches: { refreshAll: async () => {}, createBranch: async () => ({ childFile: "child.json", chatId: "child" }) },
  undoDelete: { schedule: () => {}, pending: () => false },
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
vi.mock("@/hooks/useResource", async (importOriginal) => ({
  useResourceOnMount: (await importOriginal<typeof import("@/hooks/useResource")>()).useResourceOnMount,
  useResource: () => undefined,
  useResourceState: () => ({ value: undefined, error: null }),
  useResourceFamily: () => ({}),
  useQuietResource: () => undefined,
  useQuietResourceFamily: () => ({}),
}))
vi.mock("@/features/navigation/BranchContext", () => ({ useBranchActions: () => branches }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => undoDelete }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/features/chat/messages/ChatMessage", () => ({
  AssistantMessageContent: ({ content }: { content: string }) => <div>{content}</div>,
  ChatMessage: ({ content }: { content: string }) => <div>{content}</div>,
}))
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))

beforeAll(() => { Element.prototype.scrollIntoView = () => {} })
vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })

const storedMessages: Message[] = [{ role: "user", content: "Stored question" }, { role: "assistant", content: "Stored answer" }]
const storedChat = (chatId: string): ChatHistory => ({
  messages: storedMessages, filename: `${chatId}.json`, chat_id: chatId, title: null, usage: null, parent_id: null, branch_message_idx: null, children: [], revision: "r1",
})
const paper: Attachment = { name: "paper.pdf", mime: "application/pdf", url: "/paper.pdf", active: true }

const noop = () => {}

function tabShowing(chatId: string): TabContextValue {
  return {
    tab: {
      id: "t1", chatId, historyFile: `${chatId}.json`, title: null,
      config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" }, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false,
    },
    isActive: true,
    setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
  }
}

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
  cleanup()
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
    await act(async () => load.resolve(storedChat("c1")))
    expect(tabChat.chatProps.chat.get().messages).toEqual(storedMessages)
  })

  it("tells a failed load, sends and saves nothing, and shows the chat after a retry", async () => {
    loadChatHistory.mockRejectedValueOnce(new Error("Chat not found")).mockResolvedValueOnce(storedChat("c1"))
    renderTab("c1")
    expect((await screen.findByRole("alert")).textContent).toContain("Chat not found")

    await tryToSendAndSave()
    expectNothingWritten()

    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(await screen.findByText("Stored answer")).toBeTruthy()
    expect(screen.queryByRole("alert")).toBeNull()
    await act(async () => { expect(await tabChat.turns.handleSend("Now", [])).toBe(true) })
    await waitFor(() => expect(saveChat).toHaveBeenCalledOnce())
  })

  it("loads a chat again that the tab left for one that failed to load", async () => {
    loadChatHistory.mockResolvedValueOnce(storedChat("c1")).mockRejectedValueOnce(new Error("Chat not found")).mockResolvedValueOnce(storedChat("c1"))
    const { openChat } = renderTab("c1")
    await screen.findByText("Stored answer")
    openChat("c2")
    await screen.findByRole("alert")

    openChat("c1")

    expect(await screen.findByText("Stored answer")).toBeTruthy()
    expect(screen.queryByRole("alert")).toBeNull()
  })
})

describe("a send with an attachment", () => {
  it("reports busy until the attachment is extracted, then sends the question", async () => {
    const extraction = Promise.withResolvers<unknown>()
    parseFiles.mockReturnValueOnce(extraction.promise)
    loadChatHistory.mockResolvedValueOnce(storedChat("c1"))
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
