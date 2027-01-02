// A tab's chat that another device continues meanwhile: both devices' turns are stored and shown, or the change is refused.
// - The backend is one stored chat behind stubbed API calls, refusing a stale `expectedRevision` as the real one does
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { TabContext } from "@/contexts/TabContext"
import { ApiError, type SSEEvent } from "@/lib/client"
import type { Attachment, ChatRequest, Message } from "@/lib/domain/types"
import { useTabChat } from "../useTabChat"

const { branches, branchContext, resourceHooks, settingsContext, storedChat, undoDeleteContext } = await vi.hoisted(() => import("./tabChatStubs"))
const { announceChatWrite, changeFeed } = await vi.hoisted(() => import("@/__tests__/fakeChangeFeed"))
const { backend, streams } = vi.hoisted(() => ({
  backend: {
    messages: [] as Message[],
    revision: 1,
    /** Saves wait for it, so a test can end a turn while an earlier save is on its way. */
    saveGate: null as Promise<void> | null,
    /** Reads wait for it, so a test can request a save while a catch-up is on its way. */
    loadGate: null as Promise<void> | null,
    isDeleted: false,
    /** The next saves fail, one each. */
    failingSaves: 0,
  },
  streams: { stop: false, requests: [] as ChatRequest[] },
}))

// The branch is written into its parent's file
branches.createBranch.mockImplementation(async () => {
  backend.revision++
  return { childFile: "child.json", chatId: "child" }
})

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  attachReference: async (path: string): Promise<Attachment> => ({ name: "notes.md", mime: "text/markdown", url: "", active: true, vaultPath: path, content: "new" }),
  loadChatHistory: async (filename: string) => {
    await backend.loadGate
    if (backend.isDeleted) throw new ApiError("Chat history not found", 404)
    return storedChat(structuredClone(backend.messages), { filename, revision: String(backend.revision) })
  },
  saveChat: async (_file: string, _slug: string | null, messages: Message[], { expectedRevision }: { expectedRevision?: string }) => {
    await backend.saveGate
    if (backend.failingSaves > 0) {
      backend.failingSaves--
      throw new Error("disk full")
    }
    const isStale = backend.isDeleted || expectedRevision !== String(backend.revision)
    if (expectedRevision !== undefined && isStale) throw new ApiError("stale", 412)
    backend.messages = structuredClone(messages)
    backend.isDeleted = false
    return String(++backend.revision)
  },
  createChatStream: (request: ChatRequest) => {
    const { user_msg } = request
    streams.requests.push(request)
    const aborted = Promise.withResolvers<never>()
    aborted.promise.catch(() => {})
    return {
      abort: () => aborted.reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
      async *[Symbol.asyncIterator](): AsyncGenerator<SSEEvent> {
        yield { event: "token", data: `re: ${user_msg}` }
        if (streams.stop) await aborted.promise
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

const noop = () => {}
const turn = (text: string): Message[] => [{ role: "user", content: text }, { role: "assistant", content: `re: ${text}` }]
const contents = (messages: Message[]) => messages.map((message) => message.content)
const conversation = (...questions: string[]) => contents(questions.flatMap(turn))

const tab = fakeTabContext({ chatId: "tab-chat", historyFile: "c1.json", config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" } })

/** A tab that has read the stored chat "first", "second". */
async function openTab() {
  const wrapper = ({ children }: { children: ReactNode }) => <TabContext.Provider value={tab}>{children}</TabContext.Provider>
  const { result } = renderHook(() => useTabChat({ onOpenChat: noop, onOpenItem: noop }), { wrapper })
  await waitFor(() => expect(result.current.chatProps.historyLoading).toBe(false))
  return {
    result,
    shown: () => contents(result.current.chatProps.chat.get().messages),
    send: (text: string) => act(async () => { await result.current.turns.handleSend(text, []) }),
  }
}

function continueOnOtherDevice(...questions: string[]) {
  backend.messages = [...backend.messages, ...questions.flatMap(turn)]
  backend.revision++
}

beforeEach(() => {
  backend.messages = [...turn("first"), ...turn("second")]
  backend.revision = 1
  backend.isDeleted = false
})

afterEach(() => {
  backend.saveGate = null
  backend.loadGate = null
  backend.failingSaves = 0
  streams.stop = false
  streams.requests = []
  branches.createBranch.mockClear()
})

describe("a chat another device continues while it is open", () => {
  it("shows the new turns at once, and the model reads them with the next question", async () => {
    const { shown, send } = await openTab()
    continueOnOtherDevice("theirs")
    act(() => announceChatWrite("c1.json"))
    await waitFor(() => expect(shown()).toEqual(conversation("first", "second", "theirs")))

    await send("mine")

    const [request] = streams.requests
    expect(request?.messages?.map(({ content }) => content)).toEqual(conversation("first", "second", "theirs"))
    await waitFor(() => expect(contents(backend.messages)).toEqual(conversation("first", "second", "theirs", "mine")))
  })

  it("shows the other device's answer, stored empty at first, once it is complete", async () => {
    const { shown } = await openTab()
    const [question, answer] = turn("theirs")
    for (const content of ["", answer.content]) {
      backend.messages = [...turn("first"), ...turn("second"), question, { ...answer, content }]
      backend.revision++
      act(() => announceChatWrite("c1.json"))
      await waitFor(() => expect(shown()).toEqual([...conversation("first", "second"), "theirs", content]))
    }
  })

  it("keeps the turns before one the other device edited as they are, so an open edit of them stays", async () => {
    const { result, shown } = await openTab()
    const [firstQuestion] = result.current.chatProps.chat.get().messages
    backend.messages = [...turn("first"), ...turn("second, edited")]
    backend.revision++
    act(() => announceChatWrite("c1.json"))

    await waitFor(() => expect(shown()).toEqual(conversation("first", "second, edited")))
    expect(result.current.chatProps.chat.get().messages[0]).toBe(firstQuestion)
  })

  it.each([
    { change: "switched off", isRemoved: false },
    { change: "removed", isRemoved: true },
  ])("shows that the other device $change a reference whose source changed since the last save", async ({ isRemoved }) => {
    const reference: Attachment = { name: "notes.md", mime: "text/markdown", url: "", active: true, vaultPath: "/notes.md", content: "old" }
    const [question, answer] = turn("first")
    backend.messages = [{ ...question, attachments: [reference] }, answer]
    const { result } = await openTab()
    const shownAttachments = () => result.current.chatProps.chat.get().messages[0].attachments
    await waitFor(() => expect(shownAttachments()).toMatchObject([{ active: true, content: "new" }]))

    backend.messages = [{ ...question, attachments: isRemoved ? [] : [{ ...reference, active: false }] }, answer]
    backend.revision++
    act(() => announceChatWrite("c1.json"))

    await waitFor(() => expect(shownAttachments()).toMatchObject(isRemoved ? [] : [{ active: false }]))
  })

  // A rename leaves nothing at the old file either
  it("does not store a chat again that the other device deleted or renamed", async () => {
    const { result, send } = await openTab()
    backend.isDeleted = true
    await act(async () => announceChatWrite("c1.json"))

    await send("mine")

    await waitFor(() => expect(result.current.turns.turnError).toContain("not found"))
    expect(backend.isDeleted).toBe(true)
  })

  it("keeps an answer that failed to save, and its place behind the new turns", async () => {
    const { result, shown, send } = await openTab()
    backend.failingSaves = 2
    await send("mine")
    await waitFor(() => expect(result.current.turns.turnError).toContain("disk full"))

    continueOnOtherDevice("theirs")
    act(() => announceChatWrite("c1.json"))

    await waitFor(() => expect(shown()).toEqual(conversation("first", "second", "theirs", "mine")))
  })

  it("stores a save requested before their turn arrives with that turn, also after several earlier catch-ups", async () => {
    const { shown, send } = await openTab()
    const earlier = ["theirs", "theirs again"]
    for (const [index, question] of earlier.entries()) {
      continueOnOtherDevice(question)
      act(() => announceChatWrite("c1.json"))
      await waitFor(() => expect(shown()).toEqual(conversation("first", "second", ...earlier.slice(0, index + 1))))
    }
    // A write that leaves the turns as they are
    continueOnOtherDevice()
    await act(async () => announceChatWrite("c1.json"))

    const gate = Promise.withResolvers<void>()
    backend.loadGate = gate.promise
    continueOnOtherDevice("late")
    act(() => announceChatWrite("c1.json"))
    await send("mine")
    expect(shown()).toEqual(conversation("first", "second", ...earlier, "mine"))
    await act(async () => gate.resolve())

    const everyTurn = conversation("first", "second", ...earlier, "late", "mine")
    await waitFor(() => expect(contents(backend.messages)).toEqual(everyTurn))
    expect(shown()).toEqual(everyTurn)
  })

  it("leaves a running reply alone and shows the new turns after its save", async () => {
    streams.stop = true
    const { result, shown } = await openTab()
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("mine", []) })
    await waitFor(() => expect(contents(backend.messages).slice(-2)).toEqual(["mine", ""]))
    continueOnOtherDevice("theirs")
    await act(async () => announceChatWrite("c1.json"))
    await waitFor(() => expect(shown()).toEqual(conversation("first", "second", "mine")))

    await act(async () => { result.current.chatProps.chat.cancel(); await sent })

    await waitFor(() => expect(shown()).toEqual(conversation("first", "second", "mine", "theirs")))
    expect(contents(backend.messages)).toEqual(shown())
  })
})

describe("a chat another device continued", () => {
  it("stores and shows both devices' turns after a new turn", async () => {
    const { shown, send } = await openTab()
    continueOnOtherDevice("theirs")

    await send("mine")
    await waitFor(() => expect(shown()).toEqual(conversation("first", "second", "theirs", "mine")))
    expect(contents(backend.messages)).toEqual(shown())

    await send("mine again")
    await waitFor(() => expect(contents(backend.messages)).toEqual(conversation("first", "second", "theirs", "mine", "mine again")))
    expect(shown()).toEqual(contents(backend.messages))
  })

  it.each([
    ["one turn", ["theirs"]],
    ["more turns", ["theirs", "theirs again"]],
  ])("stores and shows both devices' turns when an answer is stopped and the other device added %s", async (_case, theirs) => {
    streams.stop = true
    const { result, shown } = await openTab()
    continueOnOtherDevice(...theirs)

    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("mine", []) })
    await waitFor(() => expect(shown().at(-1)).toBe("re: mine"))
    await act(async () => { result.current.chatProps.chat.cancel(); await sent })

    await waitFor(() => expect(contents(backend.messages)).toEqual(conversation("first", "second", ...theirs, "mine")))
    expect(shown()).toEqual(contents(backend.messages))
  })

  it("stores and shows the answer in its place when the other device added a turn while it streamed", async () => {
    streams.stop = true
    const { result, shown } = await openTab()
    let sent: Promise<boolean> = Promise.resolve(false)
    act(() => { sent = result.current.turns.handleSend("mine", []) })
    await waitFor(() => expect(contents(backend.messages).slice(-2)).toEqual(["mine", ""]))
    continueOnOtherDevice("theirs")

    await act(async () => { result.current.chatProps.chat.cancel(); await sent })

    await waitFor(() => expect(shown()).toEqual(conversation("first", "second", "mine", "theirs")))
    expect(contents(backend.messages)).toEqual(shown())
  })

  it("keeps their turns when a second turn ends before the first one is stored", async () => {
    const { shown, send } = await openTab()
    continueOnOtherDevice("theirs")
    const gate = Promise.withResolvers<void>()
    backend.saveGate = gate.promise

    await send("mine")
    await send("mine again")
    await act(async () => gate.resolve())

    const everyTurn = conversation("first", "second", "theirs", "mine", "mine again")
    await waitFor(() => expect(contents(backend.messages)).toEqual(everyTurn))
    expect(shown()).toEqual(everyTurn)
  })

  it.each([
    ["at once", async () => {}],
    ["behind the save of a new turn", async (send: (text: string) => Promise<void>) => send("mine")],
  ])("refuses an edit of an earlier question %s, says so and leaves the stored turns", async (_case, before) => {
    const { result, shown, send } = await openTab()
    continueOnOtherDevice("theirs")
    const gate = Promise.withResolvers<void>()
    backend.saveGate = gate.promise
    await before(send)

    await act(async () => {
      const edited = result.current.turns.handleEditPair(2, "second, edited")
      gate.resolve()
      expect(await edited).toBe("kept")
    })

    expect(result.current.turns.turnError).toContain("another device")
    expect(contents(backend.messages).slice(0, 6)).toEqual(conversation("first", "second", "theirs"))
    expect(shown().slice(0, 4)).toEqual(conversation("first", "second"))
  })
})

describe("branching", () => {
  it("is followed by a turn that saves", async () => {
    const { result, send } = await openTab()

    await act(async () => { await result.current.chatProps.onBranch?.(0) })
    await send("after the branch")

    await waitFor(() => expect(contents(backend.messages)).toEqual(conversation("first", "second", "after the branch")))
    expect(result.current.turns.turnError).toBeNull()
  })

  it("branches at the chosen turn when saving puts another device's turns before it", async () => {
    const { result, send } = await openTab()
    // That of the question and that of its answer
    backend.failingSaves = 2
    await send("mine")
    await waitFor(() => expect(result.current.turns.turnError).toContain("disk full"))
    continueOnOtherDevice("theirs")

    await act(async () => { await result.current.chatProps.onBranch?.(2) })

    expect(contents(backend.messages)).toEqual(conversation("first", "second", "theirs", "mine"))
    expect(branches.createBranch).toHaveBeenCalledExactlyOnceWith("c1.json", 3)
  })
})
