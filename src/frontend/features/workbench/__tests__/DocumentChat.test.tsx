// The chat beside a workbench file over a stubbed backend: which thread it opens and what it tells that thread.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react"
import { useState, type ReactNode } from "react"
import type { PiInsertion } from "@/features/pi/PiComposer"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import type { ThreadHeaderProps } from "@/features/pi/ThreadView"
import { dropRestingThreads, type OpenedWorkbenchChat, type WorkbenchChatLink } from "@/lib/client"
import type { ModelRef, Subagent, ThreadItem, ThreadSummary, ThreadUsage, TranscriptItem } from "@/lib/domain/threads"
import { openedChat, workbenchThread } from "./chatFixtures"

type OpenRequest = { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }
const api = vi.hoisted(() => ({
  openWorkbenchChat: vi.fn<(request: OpenRequest) => Promise<OpenedWorkbenchChat>>(),
  fetchWorkbenchChats: vi.fn<(path: string) => Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>>(),
  markWorkbenchChatInformed: vi.fn<(path: string, threadId: string) => Promise<WorkbenchChatLink>>(),
  archiveThread: vi.fn<(threadId: string, archived: boolean) => Promise<void>>(),
  readUnmergedThreads: vi.fn(async (): Promise<string[]> => []),
  readThreadWorkspace: vi.fn(async () => ({ workspace: null, preview: null })),
  prepareWorkbench: vi.fn<(path: string) => Promise<{ path: string }>>(),
  fetchThread: vi.fn<(threadId: string) => Promise<ThreadSummary>>(),
  fetchThreadItems: vi.fn<(threadId: string) => Promise<{ items: TranscriptItem[]; earlier: { before: string; toolNames: string[] } | null }>>(),
  fetchThreadHistory: vi.fn<(threadId: string) => Promise<{ items: ThreadItem[] }>>(),
  fetchThreadPending: vi.fn(async () => []),
  fetchThreadContextUsage: vi.fn(async () => null),
  fetchThreadUiParts: vi.fn(async () => []),
  fetchThreadToolStatus: vi.fn(async () => []),
  fetchThreads: vi.fn(async (): Promise<ThreadSummary[]> => []),
  fetchPiRepositories: vi.fn(async () => []),
  fetchThreadUsage: vi.fn(async (): Promise<ThreadUsage> => ({ inputTokens: 10, outputTokens: 5, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: 1.2 })),
  readThreadSubagents: vi.fn(async (): Promise<Subagent[]> => []),
}))
vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
// The socket's end of a live thread: a subscription reads the thread at once
vi.mock("@/lib/client/streams/threadSocket", () => ({
  subscribeThread: (_threadId: string, subscriber: { onReload: () => void }) => {
    subscriber.onReload()
    return () => {}
  },
}))
vi.mock("@/features/editor/FilePanel", () => ({
  FilePanel: ({ actions, children }: { actions?: ReactNode; children: ReactNode }) => <section>{actions}{children}</section>,
}))
vi.mock("@/features/pi/PiTopBar", async (importOriginal) => ({ ...await importOriginal<typeof import("@/features/pi/PiTopBar")>(), PiPanelBar: ({ actions }: { actions?: ReactNode }) => <div>{actions}</div> }))

/** The chats' catalog: the mocked panel bar never reads it. */
const MODEL_PROPS = {} as PiCatalogProps

/** The model the shown thread runs: Pi's Haiku at thinking `low`. */
const SHOWN_MODEL: ModelRef = { harness: "pi", model: "anthropic/claude-haiku-4-5", thinking: "low" }

/** The header a running thread reports, read by the drawer for its summary's model only. */
const HEADER = { tone: "ready", controls: {}, summary: { model: SHOWN_MODEL } } as unknown as ThreadHeaderProps

vi.mock("@/features/pi/ThreadView", () => ({
  ThreadView: ({ threadId, cwd, lead, onLeadSent, insertion, renderHeader, composerTrailing }: {
    threadId: string
    cwd: string
    lead?: string
    onLeadSent?: () => void
    insertion?: PiInsertion | null
    renderHeader: (header: ThreadHeaderProps) => ReactNode
    composerTrailing?: () => ReactNode
  }) => <div>
    {renderHeader(HEADER)}
    <p>thread {threadId} in {cwd}</p>
    <pre data-testid="lead">{lead ?? "none"}</pre>
    {insertion && <p>insert {insertion.text || "-"} files {insertion.files?.length ?? 0}</p>}
    <button type="button" onClick={() => onLeadSent?.()}>send</button>
    {composerTrailing?.()}
  </div>,
}))

import { useWorkbenchChat } from "../WorkbenchChat"
import { DocumentChat } from "../DocumentChat"
import { FileChat } from "../FileChat"
import { useDocumentChat } from "@/hooks/useDocumentChat"
import { fileLead, projectLead, owedLeads } from "@/lib/workbenchLead"

const MARKDOWN = "/work/markdown/notes.md"
const MARKDOWN_CWD = "/work/markdown"

/** A workbench's chat as its owner wires it: the item holds the shown thread (starting at `threadId`), a button quotes `quoted` into the draft. */
function Harness({ chatKey, lead, threadId, originThread, onThreadChange = () => {}, quoted = "" }: {
  chatKey: string
  lead: (cwd: string) => string
  threadId?: string
  originThread?: string
  onThreadChange?: (threadId: string) => void
  quoted?: string
}) {
  const [itemThread, setItemThread] = useState(threadId)
  const onChatSessionChange = (next: string) => {
    setItemThread(next)
    onThreadChange(next)
  }
  const props = { chatSessionId: itemThread, originThread, onChatSessionChange, modelProps: MODEL_PROPS }
  const state = useWorkbenchChat(chatKey, lead, props)
  return <>
    <button type="button" onClick={() => state.quote(quoted)}>quote</button>
    <DocumentChat {...state} modelProps={MODEL_PROPS} onClose={() => {}} />
  </>
}

const leadShown = () => screen.getByTestId("lead").textContent
const markdownLead = (cwd: string) => fileLead(MARKDOWN, cwd)

/** What the live thread reads per thread id; a thread not named here is empty and was not imported. */
const userMessageThreads = new Set<string>()
const importedHistories = new Map<string, ThreadItem[]>()

const USER_ITEM: TranscriptItem = {
  id: "u1", turn: "turn-1", at: "2026-01-01T00:00:00Z", type: "user", content: [{ type: "text", text: "hi" }],
}

beforeEach(() => {
  dropRestingThreads()
  api.fetchThread.mockImplementation(async (threadId) => {
    const imported = importedHistories.has(threadId) ? { source: "pi" as const, path: "/sessions/s.jsonl", continuable: true } : null
    return workbenchThread(threadId, { cwd: MARKDOWN_CWD, imported })
  })
  api.fetchThreadItems.mockImplementation(async (threadId) => ({ items: userMessageThreads.has(threadId) ? [USER_ITEM] : [], earlier: null }))
  api.fetchThreadHistory.mockImplementation(async (threadId) => ({ items: importedHistories.get(threadId) ?? [] }))
  api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "t1", cwd: MARKDOWN_CWD }))
  api.prepareWorkbench.mockImplementation(async (path) => ({ path }))
})

afterEach(() => {
  vi.clearAllMocks()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  userMessageThreads.clear()
  importedHistories.clear()
})

describe("Opening a file's chat", () => {
  const openedResponse = {
    thread: workbenchThread("t1", { cwd: MARKDOWN_CWD }),
    link: { session_id: "t1", session_ids: ["t1"], moved: [] },
    kind: "markdown",
    cwd: MARKDOWN_CWD,
  }

  it("makes no transcript request of its own beside the live thread's", async () => {
    const { openWorkbenchChat } = await vi.importActual<typeof import("@/lib/client/api/workbench")>("@/lib/client/api/workbench")
    api.openWorkbenchChat.mockImplementation(openWorkbenchChat)
    const fetch = vi.fn(async (_url: string) => new Response(JSON.stringify(openedResponse), { headers: { "Content-Type": "application/json" } }))
    vi.stubGlobal("fetch", fetch)
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} />)

    await vi.waitFor(() => expect(leadShown()).toBe("File: notes.md"))
    expect(fetch.mock.calls.map(([url]) => new URL(url, window.location.href).pathname)).toEqual(["/api/workbench/chat"])
    expect(api.fetchThreadItems).toHaveBeenCalledExactlyOnceWith("t1", {})
  })

  it.each([
    ["an empty thread", () => {}, "File: notes.md"],
    ["a thread with a user message", () => userMessageThreads.add("t1"), "none"],
    ["an imported thread whose history holds one", () => importedHistories.set("t1", [{ kind: "user", itemId: "history:1", text: "hi", images: [], contextLabels: [] }]), "none"],
    ["an imported thread without one in its history", () => importedHistories.set("t1", []), "File: notes.md"],
    ["a thread whose loaded page holds none but leaves turns out", () => api.fetchThreadItems.mockResolvedValue({ items: [], earlier: { before: "i1", toolNames: [] } }), "none"],
  ])("leads the first prompt of %s accordingly", async (_case, arrange, expected) => {
    arrange()
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} />)
    await screen.findByText(/thread t1/)
    await act(async () => {})
    expect(leadShown()).toBe(expected)
  })
})

it("puts a quote into the chat's draft", async () => {
  render(<Harness chatKey={MARKDOWN} lead={markdownLead} quoted="picked" />)
  await screen.findByText(/thread t1/)
  fireEvent.click(screen.getByRole("button", { name: "quote" }))
  expect(screen.getByText("insert picked files 0")).toBeTruthy()
})

describe("The cost at the composer", () => {
  const ENDED_SUBAGENT: Subagent = {
    id: "s1", title: "Check the sources", model: "haiku", state: "completed", createdAt: "2026-01-01T00:00:00Z", endedAt: "2026-01-01T00:01:00Z", error: null,
  }
  const openThreadWithAgents = (id: string) => {
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id, cwd: MARKDOWN_CWD }))
    api.readThreadSubagents.mockResolvedValueOnce([ENDED_SUBAGENT])
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} />)
  }

  it("opens the thread's agents", async () => {
    openThreadWithAgents("with-cost")
    fireEvent.click(await screen.findByRole("button", { name: /1\.20.*show agents/ }))
    expect(within(screen.getByRole("dialog", { name: "Agents" })).getByText("Check the sources")).toBeTruthy()
  })

  it("leaves no empty button before the thread cost anything", async () => {
    api.fetchThreadUsage.mockResolvedValueOnce({ inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: null })
    openThreadWithAgents("without-cost")
    await waitFor(() => expect(api.fetchThreadUsage).toHaveBeenCalled())
    await act(async () => { await new Promise((resolve) => setTimeout(resolve)) })
    expect(screen.queryByRole("button", { name: /show agents/ })).toBeNull()
  })
})

describe("Markdown workbench chat", () => {
  it("opens the file's linked thread, the item learns it, and names the file to the empty thread once", async () => {
    const onThreadChange = vi.fn()
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} onThreadChange={onThreadChange} />)
    expect(await screen.findByText(`thread t1 in ${MARKDOWN_CWD}`)).toBeTruthy()
    expect(api.openWorkbenchChat).toHaveBeenCalledWith({ path: MARKDOWN, threadId: undefined })
    expect(onThreadChange).toHaveBeenCalledWith("t1")
    expect(leadShown()).toBe("File: notes.md")

    fireEvent.click(screen.getByRole("button", { name: "send" }))
    expect(leadShown()).toBe("none")
    expect(api.markWorkbenchChatInformed).not.toHaveBeenCalled()
  })

  it("tells a thread the file moved to its new path once, then clears the notice", async () => {
    userMessageThreads.add("t1")
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "t1", cwd: MARKDOWN_CWD, moved: ["t1"] }))
    api.markWorkbenchChatInformed.mockResolvedValue({ active: "t1", sessionIds: ["t1"], moved: [] })
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} threadId="t1" />)
    await screen.findByText(/thread t1/)
    expect(api.openWorkbenchChat).toHaveBeenCalledWith({ path: MARKDOWN, threadId: "t1" })
    expect(leadShown()).toBe("File: notes.md")

    fireEvent.click(screen.getByRole("button", { name: "send" }))
    expect(leadShown()).toBe("none")
    await vi.waitFor(() => expect(api.markWorkbenchChatInformed).toHaveBeenCalledWith(MARKDOWN, "t1"))
  })

  it("lists the file's threads newest first in the session menu and switches to one through the item", async () => {
    const onThreadChange = vi.fn()
    api.fetchWorkbenchChats.mockResolvedValue({
      link: { active: "t1", sessionIds: ["t1", "t2"], moved: [] },
      threads: [
        workbenchThread("t1", { cwd: MARKDOWN_CWD, title: "Fix the intro" }),
        workbenchThread("t2", { cwd: MARKDOWN_CWD, title: "File: notes.md\n\nAdd a summary", updatedAt: "2026-02-01T00:00:00Z" }),
      ],
    })
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} threadId="t1" onThreadChange={onThreadChange} />)
    await screen.findByText(/thread t1/)

    fireEvent.click(screen.getByRole("button", { name: "Sessions of this file" }))
    const titles = await screen.findAllByRole("button", { name: /^(Fix the intro|Add a summary)$/ })
    expect(titles.map((title) => title.textContent)).toEqual(["Add a summary", "Fix the intro"])
    expect(api.fetchWorkbenchChats).toHaveBeenCalledWith(MARKDOWN)
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "t2", cwd: MARKDOWN_CWD }))
    fireEvent.click(titles[0])
    expect(onThreadChange).toHaveBeenCalledWith("t2")
    expect(await screen.findByText(/thread t2/)).toBeTruthy()
    expect(api.openWorkbenchChat).toHaveBeenLastCalledWith({ path: MARKDOWN, threadId: "t2" })
  })

  it("goes on with a session that began elsewhere, found by its name", async () => {
    const onThreadChange = vi.fn()
    api.fetchWorkbenchChats.mockResolvedValue({ link: { active: "t1", sessionIds: ["t1"], moved: [] }, threads: [workbenchThread("t1", { cwd: MARKDOWN_CWD, title: "Fix the intro" })] })
    api.fetchThreads.mockResolvedValue([
      workbenchThread("t1", { cwd: MARKDOWN_CWD, title: "Fix the intro" }),
      workbenchThread("t7", { cwd: "/work/solver", title: "Train the model" }),
      workbenchThread("t8", { cwd: "/work/solver", title: "File: outliers.md\n\nPlot them" }),
    ])
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} threadId="t1" onThreadChange={onThreadChange} />)
    await screen.findByText(/thread t1/)

    fireEvent.click(screen.getByRole("button", { name: "Sessions of this file" }))
    const others = within(await screen.findByRole("region", { name: "Continue another session" }))
    await others.findByRole("button", { name: /Train the model/ })
    expect(others.queryByRole("button", { name: /Fix the intro/ })).toBeNull()
    fireEvent.change(others.getByRole("searchbox"), { target: { value: "outliers" } })
    expect(others.queryByRole("button", { name: /Train the model/ })).toBeNull()
    fireEvent.click(others.getByRole("button", { name: /File: outliers\.md/ }))
    expect(onThreadChange).toHaveBeenCalledWith("t8")
  })

  it("starts a new thread on the shown thread's model", async () => {
    const onThreadChange = vi.fn()
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} threadId="t1" onThreadChange={onThreadChange} />)
    await screen.findByText(/thread t1/)
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "t9", cwd: MARKDOWN_CWD }))
    fireEvent.click(screen.getByRole("button", { name: "New session" }))
    await vi.waitFor(() => expect(onThreadChange).toHaveBeenCalledWith("t9"))
    expect(api.openWorkbenchChat).toHaveBeenLastCalledWith({ path: MARKDOWN, new: true, model: SHOWN_MODEL })
  })

  it("archives the shown thread and starts a new one", async () => {
    api.fetchWorkbenchChats.mockResolvedValue({
      link: { active: "t1", sessionIds: ["t1"], moved: [] },
      threads: [workbenchThread("t1", { cwd: MARKDOWN_CWD, title: "Fix the intro" })],
    })
    api.archiveThread.mockResolvedValue()
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} threadId="t1" />)
    await screen.findByText(/thread t1/)
    fireEvent.click(screen.getByRole("button", { name: "Sessions of this file" }))
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "t2", cwd: MARKDOWN_CWD }))
    fireEvent.click(await screen.findByRole("button", { name: "Archive Fix the intro" }))

    expect(await screen.findByText(/thread t2/)).toBeTruthy()
    expect(api.archiveThread).toHaveBeenCalledWith("t1", true)
    expect(api.openWorkbenchChat).toHaveBeenLastCalledWith({ path: MARKDOWN, new: true, model: SHOWN_MODEL })
  })

  it("asks before it archives a thread with unmerged work", async () => {
    api.fetchWorkbenchChats.mockResolvedValue({
      link: { active: "t1", sessionIds: ["t1"], moved: [] },
      threads: [workbenchThread("t1", { cwd: MARKDOWN_CWD, title: "Fix the intro" })],
    })
    api.readUnmergedThreads.mockResolvedValueOnce(["t1"])
    api.archiveThread.mockClear()
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} threadId="t1" />)
    await screen.findByText(/thread t1/)
    fireEvent.click(screen.getByRole("button", { name: "Sessions of this file" }))
    fireEvent.click(await screen.findByRole("button", { name: "Archive Fix the intro" }))
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }))
    await act(async () => {})
    expect(api.archiveThread).not.toHaveBeenCalled()
    expect(screen.queryByRole("button", { name: "Archive Fix the intro" })).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Sessions of this file" }))
    expect(await screen.findByRole("button", { name: "Archive Fix the intro" })).toBeTruthy()
  })
})

describe("A chat that began elsewhere", () => {
  const attached = () => {
    const chat = openedChat({ id: "t9", cwd: MARKDOWN_CWD, moved: ["t9"] })
    return { ...chat, thread: { ...chat.thread, cwd: "/home/me/repo" } }
  }

  it("is told the path as its own folder sees it, also by the thread's own tab", async () => {
    userMessageThreads.add("t9")
    api.openWorkbenchChat.mockResolvedValue(attached())
    api.markWorkbenchChatInformed.mockResolvedValue({ active: "t9", sessionIds: ["t9"], moved: [] })
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} threadId="t9" />)

    await waitFor(() => expect(leadShown()).toBe(`File: ${MARKDOWN}`))
    expect(owedLeads.get()).toMatchObject([{ threadId: "t9", lead: `File: ${MARKDOWN}` }])
    act(() => owedLeads.get()[0]!.onSent())
    await waitFor(() => expect(owedLeads.get()).toEqual([]))
    expect(api.markWorkbenchChatInformed).toHaveBeenCalledExactlyOnceWith(MARKDOWN, "t9")
  })

  it("gets no message through the document's earlier chat when it cannot be attached, and is tried again with the next one", async () => {
    api.openWorkbenchChat.mockResolvedValueOnce(openedChat({ id: "t1", cwd: MARKDOWN_CWD }))
    const { result, rerender } = renderHook(({ chatSessionId }) => useWorkbenchChat(MARKDOWN, markdownLead, {
      chatSessionId, onChatSessionChange: () => {},
    }), { initialProps: { chatSessionId: "t1" } })
    await waitFor(() => expect(result.current.chat.opened?.thread.threadId).toBe("t1"))

    api.openWorkbenchChat.mockRejectedValue(new Error("The engine is down"))
    rerender({ chatSessionId: "t9" })
    await waitFor(() => expect(result.current.chat.error).toBe("The engine is down"))
    let refused!: Promise<boolean>
    act(() => { refused = result.current.submit("shorten it") })
    expect(result.current.outgoing).toBeNull()
    await expect(refused).rejects.toThrow("The engine is down")

    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "t9", cwd: "/repo" }))
    act(() => { void result.current.submit("shorten it") })
    await waitFor(() => expect(result.current.chat.opened?.thread.threadId).toBe("t9"))
    expect(result.current.outgoing?.take()?.text).toBe("shorten it")
  })

  it("gives a message back whose chat is refused its place", async () => {
    api.openWorkbenchChat.mockResolvedValue(attached())
    const { result } = renderHook(() => useWorkbenchChat(MARKDOWN, markdownLead, {
      chatSessionId: "t9", onChatSessionChange: () => {},
    }, { isOpen: false, open: async () => false }))
    let sent!: Promise<boolean>
    await act(async () => { sent = result.current.submit("shorten it") })
    await expect(sent).resolves.toBe(false)
    expect(result.current.outgoing).toBeNull()
  })

  it("answers a question about a passage before its chat has opened", async () => {
    api.openWorkbenchChat.mockResolvedValue(attached())
    const { result } = renderHook(() => useWorkbenchChat(MARKDOWN, markdownLead, {
      chatSessionId: "t9", onChatSessionChange: () => {},
    }))
    expect(await result.current.threadId()).toBe("t9")
    expect(api.openWorkbenchChat).toHaveBeenLastCalledWith({ path: MARKDOWN, threadId: "t9" })
  })
})

describe("LaTeX workbench chat", () => {
  it("names the project and the template sets to the empty thread", async () => {
    const folder = "/home/me/talk"
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "l1", cwd: folder, kind: "latex", templates: "/app/templates/latex" }))
    render(<Harness chatKey={folder} lead={(cwd) => projectLead(folder, `${folder}/main.tex`, cwd)} />)
    await screen.findByText(/thread l1/)
    await waitFor(() => expect(leadShown()).toBe(`${projectLead(folder, `${folder}/main.tex`, folder)}\nTemplates: /app/templates/latex`))
  })
})

describe("PDF chat", () => {
  const PDF = "/home/me/papers/attention.pdf"
  const PDF_CWD = "/work/pdf"

  it("waits for the extracted text, then names the PDF and its text to the empty thread", async () => {
    const { promise, resolve: ready } = Promise.withResolvers<OpenedWorkbenchChat>()
    api.openWorkbenchChat
      .mockResolvedValueOnce(openedChat({ id: "p1", cwd: PDF_CWD, kind: "pdf", pdfText: { state: "pending" } }))
      .mockReturnValueOnce(promise)
    render(<FileChat path={PDF} width={320} onClose={() => {}} modelProps={MODEL_PROPS} />)
    expect(await screen.findByText("Extracting the PDF text…")).toBeTruthy()
    expect(screen.queryByText(/^thread/)).toBeNull()
    expect(api.prepareWorkbench).toHaveBeenCalledWith(PDF)
    await vi.waitFor(() => expect(api.openWorkbenchChat).toHaveBeenLastCalledWith({ path: PDF, threadId: "p1" }))

    await act(async () => ready(openedChat({ id: "p1", cwd: PDF_CWD, kind: "pdf", pdfText: { state: "ready", path: "/docs/Mineru/attention.md" } })))
    expect(await screen.findByText(/thread p1/)).toBeTruthy()
    await waitFor(() => expect(leadShown()).toBe(`File: ${PDF}\nText: /docs/Mineru/attention.md`))
  })

  it("tries again without the old failure once a chat that failed is opened again", async () => {
    api.openWorkbenchChat.mockRejectedValueOnce(new Error("backend down"))
    const { result, rerender } = renderHook(({ isOpen }) => useDocumentChat(MARKDOWN, (cwd) => fileLead(MARKDOWN, cwd), undefined, isOpen), { initialProps: { isOpen: true } })
    await waitFor(() => expect(result.current.error).toBe("backend down"))
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "m1", cwd: MARKDOWN_CWD }))
    rerender({ isOpen: false })
    rerender({ isOpen: true })
    expect(result.current.error).toBeNull()
    await waitFor(() => expect(result.current.opened?.thread.threadId).toBe("m1"))
  })

  it("opens the thread and says so when the text could not be extracted", async () => {
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "p3", cwd: PDF_CWD, kind: "pdf", pdfText: { state: "failed" } }))
    render(<FileChat path={PDF} width={320} onClose={() => {}} modelProps={MODEL_PROPS} />)
    expect(await screen.findByText(/thread p3/)).toBeTruthy()
    expect(screen.getByText("The PDF's text could not be extracted")).toBeTruthy()
    await waitFor(() => expect(leadShown()).toBe(`File: ${PDF}`))
  })

  it("shows a thread that already knows the PDF even while its text is extracted again", async () => {
    userMessageThreads.add("p2")
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "p2", cwd: PDF_CWD, kind: "pdf", pdfText: { state: "pending" } }))
    render(<FileChat path={PDF} width={320} onClose={() => {}} modelProps={MODEL_PROPS} />)
    expect(await screen.findByText(/thread p2/)).toBeTruthy()
    expect(leadShown()).toBe("none")
  })
})

describe("A document opened from an agent's chat", () => {
  it("shows that chat without attaching it, a quote included, until a message goes out", async () => {
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "agent", cwd: MARKDOWN_CWD }))
    api.markWorkbenchChatInformed.mockResolvedValue(openedChat({ id: "agent", cwd: MARKDOWN_CWD }).link)
    userMessageThreads.add("agent")
    const onThreadChange = vi.fn()
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} originThread="agent" onThreadChange={onThreadChange} quoted="picked" />)
    await waitFor(() => expect(leadShown()).toBe("File: notes.md"))
    fireEvent.click(screen.getByRole("button", { name: "quote" }))
    expect(screen.getByText("insert picked files 0")).toBeTruthy()
    expect(api.openWorkbenchChat).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole("button", { name: "send" }))
    await waitFor(() => expect(onThreadChange).toHaveBeenCalledWith("agent"))
    expect(api.openWorkbenchChat).toHaveBeenCalledWith({ path: MARKDOWN, threadId: "agent" })
    expect(api.markWorkbenchChatInformed).toHaveBeenCalledWith(MARKDOWN, "agent")
    await waitFor(() => expect(leadShown()).toBe("none"))
  })

  it("does not bring a document back that was closed while its first message attached the chat", async () => {
    const { promise, resolve } = Promise.withResolvers<OpenedWorkbenchChat>()
    api.openWorkbenchChat.mockReturnValue(promise)
    api.markWorkbenchChatInformed.mockResolvedValue(openedChat({ id: "agent", cwd: MARKDOWN_CWD }).link)
    const onThreadChange = vi.fn()
    const { unmount } = render(<Harness chatKey={MARKDOWN} lead={markdownLead} originThread="agent" onThreadChange={onThreadChange} />)
    await waitFor(() => expect(leadShown()).toBe("File: notes.md"))
    fireEvent.click(screen.getByRole("button", { name: "send" }))
    await waitFor(() => expect(api.openWorkbenchChat).toHaveBeenCalled())
    unmount()
    await act(async () => resolve(openedChat({ id: "agent", cwd: MARKDOWN_CWD })))
    await waitFor(() => expect(api.markWorkbenchChatInformed).toHaveBeenCalled())
    expect(onThreadChange).not.toHaveBeenCalled()
  })

  it("opens the document's own chat when that chat was deleted", async () => {
    const { ApiError } = await import("@/lib/client/http/request")
    const readThread = api.fetchThread.getMockImplementation()!
    api.fetchThread.mockImplementation(async (threadId) => {
      if (threadId === "deleted") throw new ApiError("Unknown thread", 404)
      return readThread(threadId)
    })
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} originThread="deleted" />)
    expect(await screen.findByText(/thread t1/)).toBeTruthy()
    expect(api.openWorkbenchChat).toHaveBeenCalledExactlyOnceWith({ path: MARKDOWN, threadId: undefined })
  })
})
