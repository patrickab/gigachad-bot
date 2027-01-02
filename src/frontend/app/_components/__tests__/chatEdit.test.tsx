// A tab's chat sends, edits, branches and saves pairs as `useTabChat` wires them: the list, the saved history file and the composer.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { TabContext } from "@/contexts/TabContext"
import { useDraftAttachments } from "@/features/conversation/composer/useDraftAttachments"
import { ApiError, type SSEEvent, type SSEStreamResult } from "@/lib/client"
import type { ChatHistory } from "@/lib/domain/histories"
import type { Attachment, ChatRequest, Message } from "@/lib/domain/types"
import { textDrafts } from "@/lib/draftStore"
import { useTabChat } from "../useTabChat"

const { branches, branchContext, resourceHooks, settingsContext, storedChat, undoDelete, undoDeleteContext } = await vi.hoisted(() => import("./tabChatStubs"))
const { saveChat, deleteAttachment, streams, history } = vi.hoisted(() => ({
  deleteAttachment: vi.fn(async () => {}),
  saveChat: vi.fn<(...args: unknown[]) => Promise<void>>(async () => {}),
  streams: { requests: [] as unknown[], fail: false, stop: false, gate: null as Promise<void> | null, beforeDone: null as Promise<void> | null },
  history: { current: null as unknown },
}))

/** Answers "edited answer" and completes, fails before any event when `streams.fail`, or waits for its abort after the answer when `streams.stop`. The end, completed or failed, waits for `streams.beforeDone`. */
function stubStream(req: unknown): SSEStreamResult {
  streams.requests.push(req)
  const token: SSEEvent = { event: "token", data: "edited answer" }
  const aborted = Promise.withResolvers<never>()
  aborted.promise.catch(() => {})
  return {
    abort: () => aborted.reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
    async *[Symbol.asyncIterator]() {
      if (streams.fail) {
        if (streams.beforeDone) await streams.beforeDone
        throw new Error("model unavailable")
      }
      if (streams.gate) await streams.gate
      yield token
      if (streams.stop) await aborted.promise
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
  deleteAttachment,
  writeDocument: async () => {},
  parseFiles: async () => { throw new Error("parser down") },
}))
vi.mock("@/hooks/useResource", resourceHooks)
vi.mock("@/features/navigation/BranchContext", branchContext)
vi.mock("@/contexts/UndoDeleteContext", undoDeleteContext)
vi.mock("@/contexts/SettingsContext", settingsContext)

const notes: Attachment = { name: "notes.md", mime: "text/markdown", url: "/notes.md", content: "notes", active: true }
const messages: Message[] = [
  { role: "user", content: "Question 0" },
  { role: "assistant", content: "Answer 0" },
  { role: "user", content: "Question 1", attachments: [notes] },
  { role: "assistant", content: "Answer 1" },
  { role: "user", content: "Question 2" },
  { role: "assistant", content: "Answer 2" },
]

type AttachmentActions = ReturnType<typeof useTabChat>["chatProps"]["attachmentActions"]

const noop = () => {}

/** `useTabChat` for a chat holding `messages`, saved in `historyFile` or unsaved, with no composer mounted, as behind a file. */
async function renderChat(historyFile: string | null, selectedModel = "m") {
  // The tab adopts the file under the same chat, as TabManager's setHistoryFile does
  const adopted = vi.fn((file: string | null) => {
    tab = { ...tab, tab: { ...tab.tab, historyFile: file } }
    rendered.rerender()
  })
  history.current = storedChat(messages)
  let tab = fakeTabContext({ historyFile, config: { ...DEFAULT_TAB_CONFIG, selectedModel } }, { setHistoryFile: adopted })
  const wrapper = ({ children }: { children: ReactNode }) => <TabContext.Provider value={tab}>{children}</TabContext.Provider>
  const onOpenChat = vi.fn()
  const rendered = renderHook(() => useTabChat({ onOpenChat, onOpenItem: noop }), { wrapper })
  if (historyFile) await waitFor(() => expect(rendered.result.current.chatProps.chat.get().messages).toHaveLength(messages.length))
  else act(() => { rendered.result.current.chatProps.chat.update(() => messages) })
  const draftKey = () => rendered.result.current.chatProps.draftKey
  const draft = () => textDrafts.read(draftKey())
  const draftAttachments = () => renderHook(() => useDraftAttachments("c1", null, draftKey())).result.current.attachments
  /** Open the saved chat `file` holding `other` in this tab, as the chat picker does, and wait until it shows. */
  const openChat = async (file: string, other: Message[]) => {
    history.current = { ...history.current as ChatHistory, messages: other, filename: file, chat_id: "c2" }
    tab = { ...tab, tab: { ...tab.tab, chatId: "c2", historyFile: file } }
    rendered.rerender()
    await waitFor(() => expect(contents(rendered.result.current.chatProps.chat.get().messages)).toEqual(contents(other)))
  }
  return { ...rendered, draft, draftAttachments, openChat, onOpenChat, adopted }
}

const contents = (list: Message[]) => list.map((m) => m.content)
const lastSaved = () => saveChat.mock.calls.at(-1)?.[2] as Message[]
const savedFiles = () => saveChat.mock.calls.map(([historyFile]) => historyFile)

afterEach(() => {
  saveChat.mockClear()
  branches.createBranch.mockClear()
  streams.requests = []
  streams.fail = false
  streams.stop = false
  streams.gate = null
  streams.beforeDone = null
  localStorage.clear()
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
    const end = Promise.withResolvers<void>()
    streams.beforeDone = end.promise
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Attached question", [notes]) })

    await waitFor(() => expect(result.current.chatProps.chat.get().messages.at(-1)?.content).toBe("edited answer"))
    await act(async () => { end.resolve(); await sent })
    expect(contents(lastSaved()).slice(-2)).toEqual(["Attached question", "edited answer"])
  })

  it("leaves another chat opened in the tab before the reply ends alone", async () => {
    const { result, openChat } = await renderChat("c1.json")
    const start = Promise.withResolvers<void>()
    streams.gate = start.promise
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Late question", []) })
    await waitFor(() => expect(streams.requests).toHaveLength(1))

    const other: Message[] = [{ role: "user", content: "Other question" }, { role: "assistant", content: "Other answer" }]
    await openChat("c2.json", other)
    await act(async () => { start.resolve(); await sent })

    expect(contents(result.current.chatProps.chat.get().messages)).toEqual(contents(other))
    expect(savedFiles()).toEqual(["c1.json"])
  })

  it("leaves another chat opened after the reply streamed and went idle alone", async () => {
    const { result, openChat } = await renderChat("c1.json")
    const end = Promise.withResolvers<void>()
    streams.beforeDone = end.promise
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Late question", []) })
    await waitFor(() => expect(result.current.chatProps.chat.get().messages.at(-1)?.content).toBe("edited answer"))

    const other: Message[] = [{ role: "user", content: "Other question" }, { role: "assistant", content: "Other answer" }]
    await openChat("c2.json", other)
    await act(async () => { end.resolve(); await sent })

    expect(contents(result.current.chatProps.chat.get().messages)).toEqual(contents(other))
    expect(savedFiles()).toEqual(["c1.json"])
  })
})

describe("editing a pair", () => {
  it("removes the later pairs and sends the edit once, with the pair's attachments", async () => {
    const { result } = await renderChat("c1.json")

    act(() => result.current.chatProps.onEditPair(2, "Question 1, edited"))

    await waitFor(() => expect(contents(lastSaved() ?? [])).toContain("edited answer"))
    await waitFor(() => expect(contents(result.current.chatProps.chat.get().messages)).toEqual(["Question 0", "Answer 0", "Question 1, edited", "edited answer"]))
    expect(result.current.chatProps.chat.get().messages[2].attachments?.map((a) => a.name)).toEqual(["notes.md"])
    expect(contents(saveChat.mock.calls[0][2] as Message[])).toEqual(["Question 0", "Answer 0"])
    expect(streams.requests).toHaveLength(1)
    const request = streams.requests[0] as ChatRequest & { messages: { content: string }[] }
    expect(request.user_msg).toContain("notes")
    expect(request.user_msg).toContain("Question 1, edited")
    expect(request.messages.map((m) => m.content)).toEqual(["Question 0", "Answer 0"])
  })

  it("leaves the pair in place while the chat has no model", async () => {
    const { result, draft } = await renderChat("c1.json", "")

    act(() => result.current.chatProps.onEditPair(2, "Question 1, edited"))

    await waitFor(() => expect(result.current.chatProps.composerNotice).toBe("Pick a model first."))
    expect(draft()).toBe("Question 1, edited")
    expect(contents(result.current.chatProps.chat.get().messages)).toEqual(contents(messages))
    expect(streams.requests).toEqual([])
  })

  it("puts the edited text into the composer when the send fails", async () => {
    streams.fail = true
    const { result, draft } = await renderChat("c1.json")

    act(() => result.current.chatProps.onEditPair(4, "Question 2, edited"))

    await waitFor(() => expect(draft()).toBe("Question 2, edited"))
    expect(contents(saveChat.mock.calls[0][2] as Message[])).toEqual(["Question 0", "Answer 0", "Question 1", "Answer 1"])
  })

  it("leaves the composer empty when the edited question's answer is stopped", async () => {
    streams.stop = true
    const { result, draft } = await renderChat("c1.json")
    act(() => result.current.chatProps.onEditPair(4, "Question 2, edited"))
    await waitFor(() => expect(result.current.chatProps.chat.get().messages.at(-1)?.content).toBe("edited answer"))

    await act(async () => { result.current.chatProps.chat.cancel() })

    await waitFor(() => expect(contents(lastSaved())).toContain("edited answer"))
    expect(draft()).toBe("")
  })

  it("puts the edited text and the pair's attachments into the composer when those cannot be read", async () => {
    const { result, draft, draftAttachments } = await renderChat("c1.json")
    const upload: Attachment = { name: "report.pdf", mime: "application/pdf", url: "/report.pdf", active: true }
    act(() => { result.current.chatProps.chat.update((current) => [...current, { role: "user", content: "Question 3", attachments: [upload] }, { role: "assistant", content: "Answer 3" }]) })

    act(() => result.current.chatProps.onEditPair(6, "Question 3, edited"))

    await waitFor(() => expect(draft()).toBe("Question 3, edited"))
    expect(draftAttachments()).toEqual([upload])
    expect(result.current.chatProps.composerNotice).toContain("parser down")
    expect(contents(result.current.chatProps.chat.get().messages)).toEqual(contents(messages))
  })

  it("keeps every pair, sends nothing and says why when the cut cannot be saved", async () => {
    const { result, draft } = await renderChat("c1.json")
    saveChat.mockRejectedValueOnce(new Error("disk full"))

    act(() => result.current.chatProps.onEditPair(2, "Question 1, edited"))

    await waitFor(() => expect(result.current.turns.turnError).toBe("The chat could not be saved, so the turn was not edited."))
    expect(contents(result.current.chatProps.chat.get().messages)).toEqual(contents(messages))
    expect(streams.requests).toHaveLength(0)
    expect(draft()).toBe("")
  })
})

describe("branching at a pair", () => {
  it("saves the pairs the file lacks before it branches at the chosen one and opens the branch", async () => {
    const { result, onOpenChat } = await renderChat("c1.json")
    streams.fail = true
    saveChat.mockRejectedValueOnce(new Error("disk full")).mockRejectedValueOnce(new Error("disk full"))
    await act(async () => { await result.current.turns.handleSend("Unanswered question", []).catch(() => {}) })
    expect(saveChat).toHaveBeenCalledTimes(2)
    saveChat.mockClear()

    await act(async () => { await result.current.chatProps.onBranch?.(1) })

    expect(onOpenChat).toHaveBeenCalledWith("child.json")
    expect(saveChat.mock.calls[0][0]).toBe("c1.json")
    expect(contents(lastSaved()).slice(0, 7)).toEqual([...contents(messages), "Unanswered question"])
    expect(branches.createBranch).toHaveBeenCalledExactlyOnceWith("c1.json", 1)
    expect(saveChat.mock.invocationCallOrder[0]).toBeLessThan(branches.createBranch.mock.invocationCallOrder[0])
  })

  it("leaves a file that holds more pairs than the tab, written by another device, as it is", async () => {
    const { result, onOpenChat } = await renderChat("c1.json")
    history.current = { ...history.current as ChatHistory, messages: [...messages, { role: "user", content: "From the phone" }, { role: "assistant", content: "Answer" }] }

    await act(async () => { await result.current.chatProps.onBranch?.(1) })

    expect(onOpenChat).toHaveBeenCalledWith("child.json")
    expect(saveChat).not.toHaveBeenCalled()
  })

  it("stays in the chat without a branch and says why when the chat cannot be saved", async () => {
    const { result, onOpenChat } = await renderChat("c1.json")
    const unsaved: Message[] = [...messages, { role: "user", content: "Unanswered question" }, { role: "assistant", content: "" }]
    act(() => { result.current.chatProps.chat.update(() => unsaved) })
    saveChat.mockRejectedValueOnce(new Error("disk full"))

    await act(async () => { await result.current.chatProps.onBranch?.(1) })

    expect(result.current.turns.turnError).toContain("disk full")
    expect(branches.createBranch).not.toHaveBeenCalled()
    expect(onOpenChat).not.toHaveBeenCalled()
    expect(contents(result.current.chatProps.chat.get().messages)).toEqual(contents(unsaved))
  })
})

describe("saving", () => {
  it("quick saves the messages of the moment Alt+S is pressed", async () => {
    const { result } = await renderChat("c1.json")

    act(() => {
      result.current.chatProps.chat.update((current) => current.slice(0, 2))
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", altKey: true }))
    })

    await waitFor(() => expect(saveChat).toHaveBeenCalledTimes(1))
    expect(contents(lastSaved())).toEqual(["Question 0", "Answer 0"])
  })

  it("saves an untitled chat under the name asked for with its messages when named, and the tab adopts the file", async () => {
    const { result, adopted } = await renderChat(null)

    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", altKey: true })) })
    expect(result.current.saveAs.open).toBe(true)
    act(() => { result.current.chatProps.chat.update((current) => [...current, { role: "user", content: "Question 3" }]) })
    act(() => result.current.saveAs.onSave("Notes"))

    await waitFor(() => expect(result.current.saveAs.open).toBe(false))
    expect(saveChat.mock.calls[0][0]).toBe("Notes.json")
    expect(contents(lastSaved()).at(-1)).toBe("Question 3")
    expect(adopted).toHaveBeenCalledWith("Notes.json")
  })

  it.each([
    ["its name belongs to another chat", new ApiError("Chat ID mismatch", 409)],
    ["the backend is down", new TypeError("Failed to fetch")],
  ])("leaves the chat unsaved in its tab and says why when %s", async (_case, refusal) => {
    const { result, adopted } = await renderChat(null)
    saveChat.mockRejectedValueOnce(refusal)

    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", altKey: true })) })
    act(() => result.current.saveAs.onSave("Taken"))

    await waitFor(() => expect(result.current.turns.turnError).toContain("Taken"))
    expect(adopted).not.toHaveBeenCalled()
    expect(result.current.saveAs.open).toBe(false)
    expect(contents(result.current.chatProps.chat.get().messages)).toEqual(contents(messages))
  })

  it("says why an autosave failed until a later one saves the chat", async () => {
    const { result } = await renderChat("c1.json")
    saveChat.mockRejectedValueOnce(new Error("disk full"))
    const end = Promise.withResolvers<void>()
    streams.beforeDone = end.promise
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Question 3", []) })

    await waitFor(() => expect(result.current.turns.turnError).toContain("disk full"))
    await act(async () => { end.resolve(); await sent })
    await waitFor(() => expect(result.current.turns.turnError).toBeNull())
  })

  it("stores a question with an empty answer while the reply streams", async () => {
    const { result } = await renderChat("c1.json")
    const end = Promise.withResolvers<void>()
    streams.beforeDone = end.promise
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Question 3", []) })

    await waitFor(() => expect(saveChat).toHaveBeenCalledOnce())
    expect(contents(lastSaved())).toEqual([...contents(messages), "Question 3", ""])
    await act(async () => { end.resolve(); await sent })
  })

  const attachmentChanges: [string, (actions: AttachmentActions) => void, Partial<Attachment>[]][] = [
    ["switched off", ({ onToggleActive }) => onToggleActive(2, "notes.md"), [{ active: false }]],
    ["edited", ({ onContentChange }) => void onContentChange(2, "notes.md", "new notes"), [{ content: "new notes" }]],
    ["removed", ({ onRemove }) => onRemove(2, "notes.md"), []],
  ]
  it.each(attachmentChanges)("stores that an attachment was %s, when it failed with the next branch", async (_case, change, attachments) => {
    const { result } = await renderChat("c1.json")
    saveChat.mockRejectedValueOnce(new Error("disk full"))

    await act(async () => change(result.current.chatProps.attachmentActions))
    expect(lastSaved()[2].attachments).toMatchObject(attachments)
    await act(async () => { await result.current.chatProps.onBranch?.(1) })

    expect(saveChat).toHaveBeenCalledTimes(2)
    expect(lastSaved()[2].attachments).toMatchObject(attachments)
  })

  it("keeps the upload of a removed attachment whose removal could not be saved, and stores an undo", async () => {
    const { result } = await renderChat("c1.json")
    saveChat.mockRejectedValueOnce(new Error("disk full"))

    await act(async () => result.current.chatProps.attachmentActions.onRemove(2, "notes.md"))
    const [, , deleteUpload, undo] = undoDelete.schedule.mock.lastCall!

    await expect(deleteUpload()).rejects.toThrow("could not be saved")
    expect(deleteAttachment).not.toHaveBeenCalled()
    await act(async () => undo())
    expect(lastSaved()[2].attachments).toMatchObject([{ name: "notes.md" }])
  })

  it("stores a stopped answer with its question", async () => {
    streams.stop = true
    const { result } = await renderChat("c1.json")
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Stopped question", []) })
    await waitFor(() => expect(result.current.chatProps.chat.get().messages.at(-1)?.content).toBe("edited answer"))

    await act(async () => { result.current.chatProps.chat.cancel(); await sent })

    expect(saveChat).toHaveBeenCalledTimes(2)
    expect(contents(lastSaved())).toEqual([...contents(messages), "Stopped question", "edited answer"])
  })

  it("stores a failed answer with its question", async () => {
    streams.fail = true
    const { result } = await renderChat("c1.json")

    await act(async () => { await result.current.turns.handleSend("Failed question", []) })

    expect(saveChat).toHaveBeenCalledTimes(2)
    expect(contents(lastSaved()).slice(0, -1)).toEqual([...contents(messages), "Failed question"])
    expect(lastSaved().at(-1)).toMatchObject({ content: "", failure: "model unavailable" })
  })

  it("stores nothing of a question whose attachments could not be read", async () => {
    const { result } = await renderChat("c1.json")
    const upload: Attachment = { name: "report.pdf", mime: "application/pdf", url: "/report.pdf", active: true }

    await act(async () => { await expect(result.current.turns.handleSend("Unread question", [upload])).rejects.toThrow("parser down") })

    expect(streams.requests).toHaveLength(0)
    expect(saveChat).not.toHaveBeenCalled()
    expect(contents(result.current.chatProps.chat.get().messages)).toEqual(contents(messages))
  })

  it("a reply keeps streaming and is saved when the chat is saved as while it streams", async () => {
    const { result } = await renderChat(null)
    // The file holds a copy of what was saved
    saveChat.mockImplementationOnce(async (...args) => { history.current = { ...history.current as ChatHistory, messages: structuredClone(args[2] as Message[]) } })
    const start = Promise.withResolvers<void>()
    streams.gate = start.promise
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("Late question", []) })
    await waitFor(() => expect(streams.requests).toHaveLength(1))

    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", altKey: true })) })
    act(() => result.current.saveAs.onSave("Notes"))
    await waitFor(() => expect(result.current.saveAs.open).toBe(false))
    await act(async () => { start.resolve(); await sent })
    await act(async () => { await result.current.turns.handleSend("Next question", []) })

    const turns = ["Late question", "edited answer", "Next question", "edited answer"]
    expect(contents(result.current.chatProps.chat.get().messages).slice(-4)).toEqual(turns)
    expect(saveChat.mock.calls.at(-1)?.[0]).toBe("Notes.json")
    expect(contents(lastSaved()).slice(-4)).toEqual(turns)
  })

  describe("a chat named while its reply streams", () => {
    /** An unnamed chat with a streaming reply, a disk that keeps what is saved, and a Save As to "Notes" that is written on `write()`. */
    async function nameWhileStreaming() {
      const chat = await renderChat(null)
      const { result } = chat
      const files: Record<string, string[]> = {}
      const store = (args: unknown[]) => {
        files[args[0] as string] = (args[2] as Message[]).map((message) => message.failure ?? message.content)
        history.current = { ...history.current as ChatHistory, messages: structuredClone(args[2] as Message[]) }
      }
      const written = Promise.withResolvers<void>()
      saveChat.mockImplementation(async (...args) => store(args))
      saveChat.mockImplementationOnce(async (...args) => { await written.promise; store(args) })
      const end = Promise.withResolvers<void>()
      streams.beforeDone = end.promise
      let sent: Promise<boolean> = Promise.resolve(false)
      act(() => { sent = result.current.turns.handleSend("Late question", []) })
      await waitFor(() => expect(streams.requests).toHaveLength(1))
      act(() => result.current.saveAs.onSave("Notes"))
      await waitFor(() => expect(saveChat).toHaveBeenCalledOnce())
      const endReply = () => act(async () => {
        if (streams.stop) result.current.chatProps.chat.cancel()
        end.resolve()
        await sent
      })
      return { ...chat, files, endReply, write: () => act(async () => written.resolve()) }
    }

    afterEach(() => { saveChat.mockReset().mockImplementation(async () => {}) })

    it.each([
      ["completed", "after", "edited answer", {}],
      ["completed", "before", "edited answer", {}],
      ["stopped", "after", "edited answer", { stop: true }],
      ["stopped", "before", "edited answer", { stop: true }],
      ["failed", "after", "model unavailable", { fail: true }],
      ["failed", "before", "model unavailable", { fail: true }],
    ])("holds the whole %s reply when it ends %s the Save As is written", async (_ending, order, reply, stream) => {
      Object.assign(streams, stream)
      const { result, files, endReply, write, adopted } = await nameWhileStreaming()
      if (streams.stop) await waitFor(() => expect(result.current.chatProps.chat.get().messages.at(-1)?.content).toBe(reply))

      for (const step of order === "after" ? [write, endReply] : [endReply, write]) await step()

      await waitFor(() => expect(saveChat).toHaveBeenCalledTimes(2))
      expect(Object.keys(files)).toEqual(["Notes.json"])
      expect(files["Notes.json"].slice(0, -1)).toEqual([...contents(messages), "Late question"])
      expect(files["Notes.json"].at(-1)).toContain(reply)
      expect(adopted).toHaveBeenCalledExactlyOnceWith("Notes.json")
    })

    it("keeps the reply in its own file when the tab opens another chat before the Save As is written", async () => {
      const { files, endReply, write, openChat, adopted } = await nameWhileStreaming()
      await endReply()
      await openChat("c2.json", [{ role: "user", content: "Other question" }, { role: "assistant", content: "Other answer" }])

      await write()

      await waitFor(() => expect(files["Notes.json"]?.slice(-2)).toEqual(["Late question", "edited answer"]))
      expect(Object.keys(files)).toEqual(["Notes.json"])
      expect(adopted).not.toHaveBeenCalled()
    })

    it("says why the reply could not be saved", async () => {
      const { result, endReply, write } = await nameWhileStreaming()
      saveChat.mockRejectedValueOnce(new Error("disk full"))
      await endReply()

      await write()

      await waitFor(() => expect(result.current.turns.turnError).toContain("disk full"))
      await waitFor(() => expect(result.current.saveAs.open).toBe(false))
      expect(result.current.turns.turnError).toContain("disk full")
    })
  })

  it("writes nothing for a chat that was never named", async () => {
    const { result } = await renderChat(null)

    await act(async () => { await result.current.turns.handleSend("Completed question", []) })
    streams.fail = true
    await act(async () => { await result.current.turns.handleSend("Failed question", []) })

    expect(saveChat).not.toHaveBeenCalled()
  })

  it("writes two autosaves in flight in the order of their turns", async () => {
    const { result } = await renderChat("c1.json")
    const firstSave = Promise.withResolvers<void>()
    saveChat.mockReturnValueOnce(firstSave.promise)

    await act(async () => { await result.current.turns.handleSend("First", []) })
    await act(async () => { await result.current.turns.handleSend("Second", []) })
    expect(saveChat).toHaveBeenCalledTimes(1)
    await act(async () => firstSave.resolve())

    await waitFor(() => expect(saveChat).toHaveBeenCalledTimes(4))
    expect(saveChat.mock.calls.map((call) => contents(call[2] as Message[]).slice(messages.length))).toEqual([
      ["First", ""],
      ["First", "edited answer"],
      ["First", "edited answer", "Second", ""],
      ["First", "edited answer", "Second", "edited answer"],
    ])
    expect(contents(lastSaved()).slice(-4)).toEqual(["First", "edited answer", "Second", "edited answer"])
  })
})
