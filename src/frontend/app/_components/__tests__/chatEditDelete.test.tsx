import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import type { ChatInputHandle } from "@/features/chat/composer/ChatInput"
import type { SSEEvent, SSEStreamResult } from "@/lib/client"
import type { ChatHistory } from "@/lib/domain/histories"
import type { Attachment, ChatRequest, Message } from "@/lib/domain/types"
import { useTabChat } from "../useTabChat"

/** A tab's chat deletes and edits pairs as `useTabChat` wires them: the list, the saved history file and the composer. */

const { saveChat, streams, history, branches, undoDelete, enabledTools } = vi.hoisted(() => ({
  saveChat: vi.fn<(...args: unknown[]) => Promise<void>>(async () => {}),
  streams: { requests: [] as unknown[], fail: false, gate: null as Promise<void> | null, beforeDone: null as Promise<void> | null },
  history: { current: null as unknown },
  branches: {
    refreshAll: async () => {},
    createBranch: async () => ({ childFile: "child.json", chatId: "child" }),
  },
  undoDelete: { schedule: () => {}, pending: () => false },
  enabledTools: { enabledTools: [], toggleTool: () => {} },
}))

/** Answers "edited answer" and completes (after `streams.beforeDone`), or fails before any event when `streams.fail`. */
function stubStream(req: unknown): SSEStreamResult {
  streams.requests.push(req)
  const token: SSEEvent = { event: "token", data: "edited answer" }
  return {
    abort: () => {},
    async *[Symbol.asyncIterator]() {
      if (streams.fail) throw new Error("model unavailable")
      if (streams.gate) await streams.gate
      yield token
      if (streams.beforeDone) await streams.beforeDone
      yield { event: "done", data: "" }
    },
  }
}

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  loadChatHistory: async () => history.current,
  createChatStream: (req: unknown) => stubStream(req),
  saveChat,
  writeDocument: async () => {},
}))
vi.mock("@/hooks/useResource", async (importOriginal) => ({
  useResourceOnMount: (await importOriginal<typeof import("@/hooks/useResource")>()).useResourceOnMount,
  useResource: () => undefined,
  useResourceState: () => ({ value: undefined, error: null }),
  useResourceFamily: () => ({}),
}))
vi.mock("@/features/navigation/BranchContext", () => ({ useBranchActions: () => branches }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => undoDelete }))
vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => enabledTools }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))

const notes: Attachment = { name: "notes.md", mime: "text/markdown", url: "/notes.md", content: "notes", active: true }
const messages: Message[] = [
  { role: "user", content: "Question 0" },
  { role: "assistant", content: "Answer 0" },
  { role: "user", content: "Question 1", attachments: [notes] },
  { role: "assistant", content: "Answer 1" },
  { role: "user", content: "Question 2" },
  { role: "assistant", content: "Answer 2" },
]

const noop = () => {}

/** `useTabChat` for a chat holding `messages`, saved in `historyFile` or unsaved, with a stub composer. */
async function renderChat(historyFile: string | null) {
  // The tab adopts the file under the same chat, as TabManager's setHistoryFile does
  const adopted = vi.fn((file: string | null) => {
    tab = { ...tab, tab: { ...tab.tab, historyFile: file } }
    rendered.rerender()
  })
  history.current = {
    messages, filename: "c1.json", chat_id: "c1", title: null, usage: null, parent_id: null, branch_message_idx: null, children: [], revision: "r1",
  } satisfies ChatHistory
  let tab: TabContextValue = {
    tab: {
      id: "t1", chatId: "c1", historyFile, title: null,
      config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" }, projectSlug: null, workspaceItem: null, itemHidden: false,
    },
    isActive: true,
    setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: adopted, setTitle: noop,
  }
  const wrapper = ({ children }: { children: ReactNode }) => <TabContext.Provider value={tab}>{children}</TabContext.Provider>
  const rendered = renderHook(() => useTabChat({ onOpenChat: noop, onOpenItem: noop }), { wrapper })
  if (historyFile) await waitFor(() => expect(rendered.result.current.chat.get().messages).toHaveLength(messages.length))
  else act(() => { rendered.result.current.chat.update(() => messages) })
  let draft = ""
  const composer = { updateText: (update: (current: string) => string) => { draft = update(draft) } } as ChatInputHandle
  rendered.result.current.chatInputRef.current = composer
  /** Open the saved chat `file` holding `other` in this tab, as the chat picker does, and wait until it shows. */
  const openChat = async (file: string, other: Message[]) => {
    history.current = { ...history.current as ChatHistory, messages: other, filename: file, chat_id: "c2" }
    tab = { ...tab, tab: { ...tab.tab, chatId: "c2", historyFile: file } }
    rendered.rerender()
    await waitFor(() => expect(contents(rendered.result.current.chat.get().messages)).toEqual(contents(other)))
  }
  return { ...rendered, draft: () => draft, openChat, adopted }
}

const contents = (list: Message[]) => list.map((m) => m.content)
const lastSaved = () => saveChat.mock.calls.at(-1)?.[2] as Message[]

afterEach(() => {
  cleanup()
  saveChat.mockClear()
  streams.requests = []
  streams.fail = false
  streams.gate = null
  streams.beforeDone = null
})

describe("deleting a pair", () => {
  it("removes it from the chat and saves the history", async () => {
    const { result } = await renderChat("c1.json")

    act(() => result.current.turns.handleDeletePair(2))

    await waitFor(() => expect(contents(result.current.chat.get().messages)).toEqual(["Question 0", "Answer 0", "Question 2", "Answer 2"]))
    expect(saveChat).toHaveBeenCalledTimes(1)
    expect(saveChat.mock.calls[0][0]).toBe("c1.json")
    expect(contents(lastSaved())).toEqual(["Question 0", "Answer 0", "Question 2", "Answer 2"])
  })

  it("keeps the pair and says why when the history file cannot be written", async () => {
    const { result } = await renderChat("c1.json")
    saveChat.mockRejectedValueOnce(new Error("disk full"))

    act(() => result.current.turns.handleDeletePair(2))

    await waitFor(() => expect(result.current.turns.turnError).toBe("The chat could not be saved, so the turn was not deleted."))
    expect(contents(result.current.chat.get().messages)).toEqual(contents(messages))

    // The next delete that saves clears it
    act(() => result.current.turns.handleDeletePair(2))
    await waitFor(() => expect(contents(result.current.chat.get().messages)).toEqual(["Question 0", "Answer 0", "Question 2", "Answer 2"]))
    expect(result.current.turns.turnError).toBeNull()
  })
})

describe("sending a question", () => {
  it("sends the question once, as user_msg, after the earlier pairs", async () => {
    const { result } = await renderChat("c1.json")

    await act(async () => { await result.current.turns.handleSend("Plain question", []) })
    await act(async () => { await result.current.turns.handleSend("Attached question", [notes]) })

    const [plain, attached] = streams.requests as (ChatRequest & { messages: { content: string }[] })[]
    expect(plain.user_msg).toBe("Plain question")
    expect(plain.messages.map((m) => m.content).slice(-2)).toEqual(["Question 2", "Answer 2"])
    expect(attached.user_msg).toContain("notes")
    expect(attached.user_msg).toContain("Attached question")
    expect(attached.messages.map((m) => m.content).slice(-3)).toEqual(["Answer 2", "Plain question", "edited answer"])
  })

  it("streams the reply to a question with attachments before it ends", async () => {
    const { result } = await renderChat("c1.json")
    let release = () => {}
    streams.beforeDone = new Promise((resolve) => { release = resolve })
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Attached question", [notes]) })

    await waitFor(() => expect(result.current.chat.get().messages.at(-1)?.content).toBe("edited answer"))
    await act(async () => { release(); await sent })
    expect(contents(lastSaved()).slice(-2)).toEqual(["Attached question", "edited answer"])
  })

  it("leaves another chat opened in the tab before the reply ends alone", async () => {
    const { result, openChat } = await renderChat("c1.json")
    let release = () => {}
    streams.gate = new Promise((resolve) => { release = resolve })
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Late question", []) })
    await waitFor(() => expect(streams.requests).toHaveLength(1))

    const other: Message[] = [{ role: "user", content: "Other question" }, { role: "assistant", content: "Other answer" }]
    await openChat("c2.json", other)
    await act(async () => { release(); await sent })

    expect(contents(result.current.chat.get().messages)).toEqual(contents(other))
    expect(saveChat).not.toHaveBeenCalled()
  })

  it("leaves another chat opened after the reply streamed and went idle alone", async () => {
    const { result, openChat } = await renderChat("c1.json")
    let release = () => {}
    streams.beforeDone = new Promise((resolve) => { release = resolve })
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Late question", []) })
    await waitFor(() => expect(result.current.chat.get().messages.at(-1)?.content).toBe("edited answer"))

    const other: Message[] = [{ role: "user", content: "Other question" }, { role: "assistant", content: "Other answer" }]
    await openChat("c2.json", other)
    await act(async () => { release(); await sent })

    expect(contents(result.current.chat.get().messages)).toEqual(contents(other))
    expect(saveChat).not.toHaveBeenCalled()
  })
})

describe("editing a pair", () => {
  it("removes the later pairs and sends the edit once, with the pair's attachments", async () => {
    const { result } = await renderChat("c1.json")

    act(() => result.current.onEditPair(2, "Question 1, edited"))

    await waitFor(() => expect(contents(lastSaved() ?? [])).toContain("edited answer"))
    await waitFor(() => expect(contents(result.current.chat.get().messages)).toEqual(["Question 0", "Answer 0", "Question 1, edited", "edited answer"]))
    expect(result.current.chat.get().messages[2].attachments?.map((a) => a.name)).toEqual(["notes.md"])
    expect(contents(saveChat.mock.calls[0][2] as Message[])).toEqual(["Question 0", "Answer 0"])
    expect(streams.requests).toHaveLength(1)
    const request = streams.requests[0] as ChatRequest & { messages: { content: string }[] }
    expect(request.user_msg).toContain("notes")
    expect(request.user_msg).toContain("Question 1, edited")
    expect(request.messages.map((m) => m.content)).toEqual(["Question 0", "Answer 0"])
  })

  it("puts the edited text into the composer when the send fails", async () => {
    streams.fail = true
    const { result, draft } = await renderChat("c1.json")

    act(() => result.current.onEditPair(4, "Question 2, edited"))

    await waitFor(() => expect(draft()).toBe("Question 2, edited"))
    expect(contents(saveChat.mock.calls[0][2] as Message[])).toEqual(["Question 0", "Answer 0", "Question 1", "Answer 1"])
  })

  it("keeps every pair, sends nothing and says why when the cut cannot be saved", async () => {
    const { result, draft } = await renderChat("c1.json")
    saveChat.mockRejectedValueOnce(new Error("disk full"))

    act(() => result.current.onEditPair(2, "Question 1, edited"))

    await waitFor(() => expect(result.current.turns.turnError).toBe("The chat could not be saved, so the turn was not edited."))
    expect(contents(result.current.chat.get().messages)).toEqual(contents(messages))
    expect(streams.requests).toHaveLength(0)
    expect(draft()).toBe("")
  })
})

describe("saving", () => {
  it("quick saves the messages of the moment Alt+S is pressed", async () => {
    const { result } = await renderChat("c1.json")

    act(() => {
      result.current.chat.update((current) => current.slice(0, 2))
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", altKey: true }))
    })

    await waitFor(() => expect(saveChat).toHaveBeenCalledTimes(1))
    expect(contents(lastSaved())).toEqual(["Question 0", "Answer 0"])
  })

  it("saves an untitled chat under the name asked for with its messages when named, and the tab adopts the file", async () => {
    const { result, adopted } = await renderChat(null)

    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", altKey: true })) })
    expect(result.current.saveAs.open).toBe(true)
    act(() => { result.current.chat.update((current) => [...current, { role: "user", content: "Question 3" }]) })
    act(() => result.current.saveAs.onSave("Notes"))

    await waitFor(() => expect(result.current.saveAs.open).toBe(false))
    expect(saveChat.mock.calls[0][0]).toBe("Notes.json")
    expect(contents(lastSaved()).at(-1)).toBe("Question 3")
    expect(adopted).toHaveBeenCalledWith("Notes.json")
  })

  it("a reply keeps streaming and is saved when the chat is saved as while it streams", async () => {
    const { result } = await renderChat(null)
    // The file holds a copy of what was saved
    saveChat.mockImplementationOnce(async (...args) => { history.current = { ...history.current as ChatHistory, messages: structuredClone(args[2] as Message[]) } })
    let release = () => {}
    streams.gate = new Promise((resolve) => { release = resolve })
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Late question", []) })
    await waitFor(() => expect(streams.requests).toHaveLength(1))

    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", altKey: true })) })
    act(() => result.current.saveAs.onSave("Notes"))
    await waitFor(() => expect(result.current.saveAs.open).toBe(false))
    await act(async () => { release(); await sent })
    await act(async () => { await result.current.turns.handleSend("Next question", []) })

    const turns = ["Late question", "edited answer", "Next question", "edited answer"]
    expect(contents(result.current.chat.get().messages).slice(-4)).toEqual(turns)
    expect(saveChat.mock.calls.at(-1)?.[0]).toBe("Notes.json")
    expect(contents(lastSaved()).slice(-4)).toEqual(turns)
  })

  it("writes two autosaves in flight in the order of their turns", async () => {
    const { result } = await renderChat("c1.json")
    let release = () => {}
    saveChat.mockImplementationOnce(() => new Promise((resolve) => { release = resolve }))

    await act(async () => { await result.current.turns.handleSend("First", []) })
    await act(async () => { await result.current.turns.handleSend("Second", []) })
    expect(saveChat).toHaveBeenCalledTimes(1)
    await act(async () => { release() })

    await waitFor(() => expect(saveChat).toHaveBeenCalledTimes(2))
    expect(contents(saveChat.mock.calls[0][2] as Message[]).slice(-2)).toEqual(["First", "edited answer"])
    expect(contents(lastSaved()).slice(-4)).toEqual(["First", "edited answer", "Second", "edited answer"])
  })
})
