// The file chat of the desktop workbench through its real hook: which thread shows, the lead its first prompt owes and
// how often its transcript is requested. The thread view, panel and chat routes are mocked; thread reads and the socket
// reach a fake backend.
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { useEffect, useState, type ReactNode } from "react"
import type { PiInsertion } from "@/features/pi/PiComposer"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import type { ThreadHeaderProps } from "@/features/pi/ThreadView"
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
import { liveThread, type OpenedWorkbenchChat, type WorkbenchChatLink } from "@/lib/client"
=======
import type { OpenedWorkbenchChat, WorkbenchChatLink } from "@/lib/client"
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
import type { ModelRef, ThreadItem, ThreadSummary, TranscriptItem } from "@/lib/domain/threads"
import { openedChat, threadSummary } from "./chatFixtures"

type OpenRequest = { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }
const api = vi.hoisted(() => ({
  openWorkbenchChat: vi.fn<(request: OpenRequest) => Promise<OpenedWorkbenchChat>>(),
  fetchWorkbenchChats: vi.fn<(path: string) => Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>>(),
  markWorkbenchChatInformed: vi.fn<(path: string, threadId: string) => Promise<WorkbenchChatLink>>(),
  archiveThread: vi.fn<(threadId: string, archived: boolean) => Promise<void>>(),
  prepareWorkbench: vi.fn<(path: string) => Promise<{ path: string }>>(),
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
}))
// The thread's own reads stay real and reach the fake backend below, so their requests can be counted
vi.mock(import("@/lib/client/api"), async (importOriginal) => ({ ...await importOriginal(), ...api }))
=======
  fetchThread: vi.fn<(threadId: string) => Promise<ThreadSummary>>(),
  fetchThreadItems: vi.fn<(threadId: string) => Promise<TranscriptItem[]>>(),
  fetchThreadHistory: vi.fn<(threadId: string) => Promise<{ items: ThreadItem[] }>>(),
  fetchThreadCheckpoints: vi.fn(async () => []),
  fetchThreadPending: vi.fn(async () => []),
  fetchThreadContextUsage: vi.fn(async () => null),
  fetchThreadUiParts: vi.fn(async () => []),
  fetchThreadToolStatus: vi.fn(async () => []),
  ApiError: class extends Error { status = 0 },
}))
vi.mock("@/lib/client/api", () => api)
// The socket's end of a live thread: a subscription reads the thread at once
vi.mock("@/lib/client/streams/threadSocket", () => ({
  subscribeThread: (_threadId: string, subscriber: { onReload: () => void }) => {
    subscriber.onReload()
    return () => {}
  },
}))
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
vi.mock("@/features/editor/FilePanel", () => ({
  FilePanel: ({ actions, children }: { actions?: ReactNode; children: ReactNode }) => <section>{actions}{children}</section>,
}))
vi.mock("@/features/pi/PiTopBar", () => ({ PiPanelBar: ({ actions }: { actions?: ReactNode }) => <div>{actions}</div> }))

/** The chats' catalog: the mocked panel bar never reads it. */
const MODEL_PROPS = {} as PiCatalogProps

/** The model the shown thread runs: Pi's Haiku at thinking `low`. */
const SHOWN_MODEL: ModelRef = { harness: "pi", model: "anthropic/claude-haiku-4-5", thinking: "low" }

/** The header a running thread reports, read by the drawer for its summary's model only. */
const HEADER = { tone: "ready", controls: {}, summary: { model: SHOWN_MODEL } } as unknown as ThreadHeaderProps

vi.mock("@/features/pi/ThreadView", () => ({
  ThreadView: ({ threadId, cwd, lead, onLeadSent, insertion, renderHeader }: {
    threadId: string
    cwd: string
    lead?: string
    onLeadSent?: () => void
    insertion?: PiInsertion | null
    renderHeader: (header: ThreadHeaderProps) => ReactNode
  }) => {
    // Holds the live thread like the real view, so a second read of it would show
    useEffect(() => liveThread(threadId).attach(), [threadId])
    return <div>
      {renderHeader(HEADER)}
      <p>thread {threadId} in {cwd}</p>
      <pre data-testid="lead">{lead ?? "none"}</pre>
      {insertion && <p>insert {insertion.text || "-"} files {insertion.files?.length ?? 0}</p>}
      <button type="button" onClick={() => onLeadSent?.()}>send</button>
    </div>
  },
}))

import { useWorkbenchChat, WorkbenchChat } from "../WorkbenchChat"
import { FileChat } from "../FileChat"
import { fileLead, projectLead } from "@/lib/workbenchLead"

const MARKDOWN = "/work/markdown/notes.md"
const MARKDOWN_CWD = "/work/markdown"

/** A workbench's chat as its owner wires it: the item holds the shown thread (starting at `threadId`), the drawer starts `open`, a button quotes `quoted` into the draft. */
function Harness({ chatKey, lead, threadId, onThreadChange = () => {}, quoted = "", open = true }: {
  chatKey: string
  lead: (cwd: string) => string
  threadId?: string
  onThreadChange?: (threadId: string) => void
  quoted?: string
  open?: boolean
}) {
  const [itemThread, setItemThread] = useState(threadId)
  const [drawerOpen, setDrawerOpen] = useState(open)
  const onChatSessionChange = (next: string) => {
    setItemThread(next)
    onThreadChange(next)
  }
  const props = { chatSessionId: itemThread, onChatSessionChange, drawerOpen, onDrawerOpenChange: setDrawerOpen, modelProps: MODEL_PROPS }
  const state = useWorkbenchChat(chatKey, lead, props)
  return <>
    <button type="button" onClick={() => state.quote(quoted)}>quote</button>
    <WorkbenchChat state={state} {...props} />
  </>
}

const leadShown = () => screen.getByTestId("lead").textContent
const markdownLead = (cwd: string) => fileLead(MARKDOWN, cwd)

<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
/** What the fake backend holds of a thread: its items, and for an imported one the history before the import. */
interface StoredThread {
  items?: TranscriptItem[]
  history?: ThreadItem[]
  /** Answers the items request once it resolves. */
  itemsGate?: Promise<void>
}

const storedThreads = new Map<string, StoredThread>()
/** The paths requested from the fake backend. */
const requests: string[] = []

const USER_ITEM: TranscriptItem = { id: "u1", turn: "turn-1", at: "2026-01-01T00:00:00Z", type: "user", content: [{ type: "text", text: "hi" }] }
const USER_HISTORY_ITEM: ThreadItem = { kind: "user", itemId: "history:u1", text: "hi", images: [], contextLabels: [] }

const storeUserMessage = (threadId: string) => storedThreads.set(threadId, { items: [USER_ITEM] })

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const path = new URL(String(input)).pathname
  requests.push(path)
  const [, threadId, resource = ""] = path.match(/\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  if (!threadId) throw new Error(`Unexpected request ${path}`)
  const stored = storedThreads.get(threadId) ?? {}
  if (resource === "/items") await stored.itemsGate
  const imported = stored.history ? { source: "pi" } : null
  const bodies: Record<string, unknown> = {
    "": { ...threadSummary({ id: threadId, cwd: MARKDOWN_CWD }), imported },
    "/items": { items: stored.items ?? [] },
    "/history": { items: stored.history ?? [], complete: true },
    "/checkpoints": [],
    "/pending": [],
    "/context-usage": null,
    "/ui-parts": { parts: [] },
    "/tool-status": { lines: [] },
  }
  if (!(resource in bodies)) throw new Error(`Unexpected request ${path}`)
  return new Response(JSON.stringify(bodies[resource]), { headers: { "Content-Type": "application/json" } })
}

/** The page's thread socket, open right after it is created. */
class FakeSocket {
  static OPEN = 1
  readyState = 0
  onopen: (() => void) | null = null
  onmessage: (() => void) | null = null
  onclose: (() => void) | null = null

  constructor() {
    queueMicrotask(() => {
      this.readyState = FakeSocket.OPEN
      this.onopen?.()
    })
  }

  send() {}

  close() {}
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

=======
/** What the live thread reads per thread id; a thread not named here is empty and was not imported. */
const userMessageThreads = new Set<string>()
const importedHistories = new Map<string, ThreadItem[]>()

const USER_ITEM: TranscriptItem = {
  id: "u1", turn: "turn-1", at: "2026-01-01T00:00:00Z", type: "user", content: [{ type: "text", text: "hi" }],
}

>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
beforeEach(() => {
  api.fetchThread.mockImplementation(async (threadId) => {
    const imported = importedHistories.has(threadId) ? { harness: "pi", sessionId: "s", importedAt: "2026-01-01T00:00:00Z" } : null
    return { ...threadSummary({ id: threadId, cwd: MARKDOWN_CWD }), imported } as ThreadSummary
  })
  api.fetchThreadItems.mockImplementation(async (threadId) => (userMessageThreads.has(threadId) ? [USER_ITEM] : []))
  api.fetchThreadHistory.mockImplementation(async (threadId) => ({ items: importedHistories.get(threadId) ?? [] }))
  api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "t1", cwd: MARKDOWN_CWD }))
  api.prepareWorkbench.mockImplementation(async (path) => ({ path }))
})

afterEach(() => {
  cleanup()
  storedThreads.clear()
  requests.length = 0
  vi.clearAllMocks()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  userMessageThreads.clear()
  importedHistories.clear()
})

describe("Opening a file's chat", () => {
  const openedResponse = {
    thread: threadSummary({ id: "t1", cwd: MARKDOWN_CWD }),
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
    expect(api.fetchThreadItems).toHaveBeenCalledExactlyOnceWith("t1")
  })

  it.each([
    ["an empty thread", () => {}, "File: notes.md"],
    ["a thread with a user message", () => userMessageThreads.add("t1"), "none"],
    ["an imported thread whose history holds one", () => importedHistories.set("t1", [{ kind: "user", itemId: "history:1", text: "hi", images: [], contextLabels: [] }]), "none"],
  ])("leads the first prompt of %s accordingly", async (_case, arrange, expected) => {
    arrange()
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} />)
    await screen.findByText(/thread t1/)
    await act(async () => {})
    expect(leadShown()).toBe(expected)
  })
})

describe("Workbench chat drawer", () => {
  it("opens no thread while the drawer is closed, a quote opens the drawer and then the chat", async () => {
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} quoted="picked" open={false} />)
    await act(async () => {})
    expect(api.openWorkbenchChat).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole("button", { name: "quote" }))
    expect(await screen.findByText(/thread t1/)).toBeTruthy()
    expect(api.openWorkbenchChat).toHaveBeenCalledExactlyOnceWith({ path: MARKDOWN, threadId: undefined })
    expect(screen.getByText("insert picked files 0")).toBeTruthy()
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

  it("owes no lead to a thread that already holds a user message", async () => {
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
    storeUserMessage("t1")
=======
    userMessageThreads.add("t1")
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} threadId="t1" />)
    await screen.findByText(/thread t1/)
    await act(async () => {})
    expect(leadShown()).toBe("none")
  })

  it.each<[string, StoredThread, string]>([
    ["without a user message", {}, "File: notes.md"],
    ["with a user message", { items: [USER_ITEM] }, "none"],
    ["imported with a user message in its history", { history: [USER_HISTORY_ITEM] }, "none"],
    ["imported without one in its history", { history: [] }, "File: notes.md"],
  ])("reads the items of a thread %s once and leads its first prompt accordingly", async (_case, stored, expectedLead) => {
    storedThreads.set("t1", stored)
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} />)
    await screen.findByText(/thread t1/)
    await act(async () => {})

    expect(leadShown()).toBe(expectedLead)
    expect(requests.filter((path) => path.endsWith("/t1/items"))).toHaveLength(1)
    expect(requests.filter((path) => path.endsWith("/t1/history"))).toHaveLength(stored.history ? 1 : 0)
  })

  it("offers no prompt before the transcript has loaded, then leads by what it holds", async () => {
    const { promise, resolve: answerItems } = Promise.withResolvers<void>()
    storedThreads.set("t1", { items: [USER_ITEM], itemsGate: promise })
    render(<Harness chatKey={MARKDOWN} lead={markdownLead} />)
    await vi.waitFor(() => expect(requests.some((path) => path.endsWith("/t1/items"))).toBe(true))
    expect(screen.queryByRole("button", { name: "send" })).toBeNull()

    await act(async () => answerItems())
    expect(await screen.findByText(/thread t1/)).toBeTruthy()
    expect(leadShown()).toBe("none")
  })

  it("tells a thread the file moved to its new path once, then clears the notice", async () => {
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
    storeUserMessage("t1")
=======
    userMessageThreads.add("t1")
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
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
        threadSummary({ id: "t1", cwd: MARKDOWN_CWD, title: "Fix the intro" }),
        threadSummary({ id: "t2", cwd: MARKDOWN_CWD, title: "File: notes.md\n\nAdd a summary", updatedAt: "2026-02-01T00:00:00Z" }),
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
      threads: [threadSummary({ id: "t1", cwd: MARKDOWN_CWD, title: "Fix the intro" })],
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
})

describe("LaTeX workbench chat", () => {
  it("names the project and the template sets to the empty thread", async () => {
    const folder = "/home/me/talk"
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "l1", cwd: folder, kind: "latex", templates: "/app/templates/latex" }))
    render(<Harness chatKey={folder} lead={(cwd) => projectLead(folder, `${folder}/main.tex`, cwd)} />)
    await screen.findByText(/thread l1/)
    expect(leadShown()).toBe(`${projectLead(folder, `${folder}/main.tex`, folder)}\nTemplates: /app/templates/latex`)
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
    expect(leadShown()).toBe(`File: ${PDF}\nText: /docs/Mineru/attention.md`)
  })

  it("opens the thread and says so when the text could not be extracted", async () => {
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "p3", cwd: PDF_CWD, kind: "pdf", pdfText: { state: "failed" } }))
    render(<FileChat path={PDF} width={320} onClose={() => {}} modelProps={MODEL_PROPS} />)
    expect(await screen.findByText(/thread p3/)).toBeTruthy()
    expect(screen.getByText("The PDF's text could not be extracted")).toBeTruthy()
    expect(leadShown()).toBe(`File: ${PDF}`)
  })

  it("shows a thread that already knows the PDF even while its text is extracted again", async () => {
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
    storeUserMessage("p2")
=======
    userMessageThreads.add("p2")
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
    api.openWorkbenchChat.mockResolvedValue(openedChat({ id: "p2", cwd: PDF_CWD, kind: "pdf", pdfText: { state: "pending" } }))
    render(<FileChat path={PDF} width={320} onClose={() => {}} modelProps={MODEL_PROPS} />)
    expect(await screen.findByText(/thread p2/)).toBeTruthy()
    expect(leadShown()).toBe("none")
  })
})
