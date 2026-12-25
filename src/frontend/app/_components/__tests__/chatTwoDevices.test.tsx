// A tab's chat that another device continues meanwhile: both devices' turns are stored and shown, or the change is refused.
// - The backend is one stored chat behind stubbed API calls, refusing a stale `expectedRevision` as the real one does
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { ApiError, type SSEEvent } from "@/lib/client"
import type { Message } from "@/lib/domain/types"
import { useTabChat } from "../useTabChat"

const { backend, streams, branches, undoDelete, enabledTools } = vi.hoisted(() => {
  const backend = {
    messages: [] as unknown[],
    revision: 1,
    /** Saves wait for it, so a test can end a turn while an earlier save is on its way. */
    saveGate: null as Promise<void> | null,
    /** The next saves fail, one each. */
    failingSaves: 0,
  }
  return {
    backend,
    streams: { stop: false },
    branches: {
      refreshAll: async () => {},
      // The branch is written into its parent's file
      createBranch: vi.fn(async (_file: string, _pairIndex: number) => {
        backend.revision++
        return { childFile: "child.json", chatId: "child" }
      }),
    },
    undoDelete: { schedule: () => {}, pending: () => false },
    enabledTools: { enabledTools: [], toggleTool: () => {} },
  }
})

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  loadChatHistory: async (filename: string) => ({
    messages: structuredClone(backend.messages), filename, chat_id: "c1", title: null, usage: null, parent_id: null, branch_message_idx: null, children: [],
    revision: String(backend.revision),
  }),
  saveChat: async (_file: string, _slug: string | null, messages: Message[], { expectedRevision }: { expectedRevision?: string }) => {
    await backend.saveGate
    if (backend.failingSaves > 0) {
      backend.failingSaves--
      throw new Error("disk full")
    }
    if (expectedRevision !== undefined && expectedRevision !== String(backend.revision)) throw new ApiError("stale", 412)
    backend.messages = structuredClone(messages)
    return String(++backend.revision)
  },
  createChatStream: ({ user_msg }: { user_msg: string }) => {
    let abort = () => {}
    const aborted = new Promise<never>((_, reject) => { abort = () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })) })
    aborted.catch(() => {})
    return {
      abort: () => abort(),
      async *[Symbol.asyncIterator](): AsyncGenerator<SSEEvent> {
        yield { event: "token", data: `re: ${user_msg}` }
        if (streams.stop) await aborted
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
}))
vi.mock("@/features/navigation/BranchContext", () => ({ useBranchActions: () => branches }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => undoDelete }))
vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => enabledTools }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))

const noop = () => {}
const turn = (text: string): Message[] => [{ role: "user", content: text }, { role: "assistant", content: `re: ${text}` }]
const contents = (messages: unknown[]) => (messages as Message[]).map((message) => message.content)
const conversation = (...questions: string[]) => contents(questions.flatMap(turn))

const tab: TabContextValue = {
  tab: {
    id: "t1", chatId: "tab-chat", historyFile: "c1.json", title: null,
    config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" }, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false,
  },
  isActive: true,
  setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
}

/** A tab that has read the stored chat "first", "second". */
async function openTab() {
  const wrapper = ({ children }: { children: ReactNode }) => <TabContext.Provider value={tab}>{children}</TabContext.Provider>
  const { result } = renderHook(() => useTabChat({ onOpenChat: noop, onOpenItem: noop }), { wrapper })
  await waitFor(() => expect(result.current.historyLoading).toBe(false))
  return {
    result,
    shown: () => contents(result.current.chat.get().messages),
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
})

afterEach(() => {
  cleanup()
  backend.saveGate = null
  backend.failingSaves = 0
  streams.stop = false
  branches.createBranch.mockClear()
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
    await act(async () => { result.current.chat.cancel(); await sent })

    await waitFor(() => expect(contents(backend.messages)).toEqual(conversation("first", "second", ...theirs, "mine")))
    expect(shown()).toEqual(contents(backend.messages))
  })

  it("keeps their turns when a second turn ends before the first one is stored", async () => {
    const { shown, send } = await openTab()
    continueOnOtherDevice("theirs")
    let release = () => {}
    backend.saveGate = new Promise((resolve) => { release = resolve })

    await send("mine")
    await send("mine again")
    await act(async () => release())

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
    let release = () => {}
    backend.saveGate = new Promise((resolve) => { release = resolve })
    await before(send)

    await act(async () => {
      const edited = result.current.turns.handleEditPair(2, "second, edited")
      release()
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

    await act(async () => { await result.current.onBranch?.(0) })
    await send("after the branch")

    await waitFor(() => expect(contents(backend.messages)).toEqual(conversation("first", "second", "after the branch")))
    expect(result.current.turns.turnError).toBeNull()
  })

  it("branches at the chosen turn when saving puts another device's turns before it", async () => {
    const { result, send } = await openTab()
    backend.failingSaves = 1
    await send("mine")
    await waitFor(() => expect(result.current.turns.turnError).toContain("disk full"))
    continueOnOtherDevice("theirs")

    await act(async () => { await result.current.onBranch?.(2) })

    expect(contents(backend.messages)).toEqual(conversation("first", "second", "theirs", "mine"))
    expect(branches.createBranch).toHaveBeenCalledExactlyOnceWith("c1.json", 3)
  })
})
