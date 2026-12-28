// Tests of the `/btw` side questions: parsing them, reading them from their fork's transcript, their panel, and what a question sent to a fork carries and reports.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { BtwPanel } from "../BtwPanel"
import { parseSideQuestion, sideQuestionText, sideQuestionThread, type BtwThread } from "../btw"
import type { ThreadItem, ThreadStatus, ThreadSummary, Transcript } from "@/lib/client"
import { useThreadSideQuestion } from "../useThreadSideQuestion"
import { backend, bodiesOf, FakeSocket, installFakeThreadBackend, resetFakeThreadBackend, threadSummary, userItem } from "./fakeThreadBackend"

vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <div>{content}</div> }))

const revealPanelTab = vi.hoisted(() => vi.fn())
vi.mock("@/features/editor/FilePanel", () => ({
  useOpenFile: () => () => {},
  useRevealPanelTab: () => revealPanelTab,
  PinnedPanel: ({ children, onClose }: { children: ReactNode; onClose: () => void }) => <><button onClick={onClose}>Close tab</button>{children}</>,
}))

const thread = (over: Partial<BtwThread> = {}): BtwThread => ({ id: "btw-1", question: "why?", answer: "because", status: "done", followUps: [], createdAt: "2026-01-01T00:00:00Z", ...over })

afterEach(cleanup)

describe("BtwPanel", () => {
  const actions = () => ({ followUp: vi.fn(), cancel: vi.fn(), dismiss: vi.fn(), dismissReadError: vi.fn() })

  it("shows the newest thread, follows up with Enter, closes with Esc and x", () => {
    const a = actions()
    render(<BtwPanel threads={[thread({ id: "old", question: "older q" }), thread({ id: "btw-2", question: "newest q", followUps: [{ question: "and?", answer: "more", status: "done", createdAt: "t" }] })]} readError={null} actions={a} />)
    expect(screen.getByText("newest q")).toBeTruthy()
    expect(screen.getByText("more")).toBeTruthy()
    const input = screen.getByRole("textbox", { name: "Follow-up" })
    fireEvent.change(input, { target: { value: "next" } })
    fireEvent.keyDown(input, { key: "Enter" })
    expect(a.followUp).toHaveBeenCalledWith("btw-2", "next")
    fireEvent.keyDown(input, { key: "Escape" })
    expect(a.dismiss).toHaveBeenCalledWith("btw-2")
    fireEvent.click(screen.getByRole("button", { name: "Close side question" }))
    expect(a.dismiss).toHaveBeenCalledTimes(2)
    expect(screen.getByText("Earlier (1)")).toBeTruthy()
  })
})

const engineDown = () => Response.json({ detail: "The engine is down" }, { status: 503 })

/**
 * Answer `POST failingPath` with a failure, the side-question route with fork `t-fork` and its list with `listForks`;
 * the rest goes to the fake backend.
 */
function answerFork(failingPath: string | null, listForks: () => Response | Promise<Response> = () => Response.json([])) {
  installFakeThreadBackend()
  const threadBackend = vi.mocked(fetch).getMockImplementation()!
  vi.mocked(fetch).mockImplementation(async (input, init) => {
    const path = new URL(String(input)).pathname.replace(/^.*\/api/, "")
    if (init?.method === "POST" && path === failingPath) return engineDown()
    if (path === "/threads/t1/side-questions") return init?.method === "POST" ? Response.json(threadSummary("t-fork")) : listForks()
    return threadBackend(input, init)
  })
}

beforeEach(() => {
  backend.threads.set("t1", { summary: threadSummary("t1"), items: [] })
  backend.threads.set("t-fork", { summary: threadSummary("t-fork"), items: [] })
})
afterEach(() => {
  resetFakeThreadBackend()
  vi.unstubAllGlobals()
})

describe("a /btw question with an image", () => {
  const IMAGE = { mimeType: "image/png", data: btoa("frog") }

  it("reaches the fork with the image", async () => {
    answerFork(null)
    const { result } = renderHook(() => useThreadSideQuestion("t1"))
    expect(revealPanelTab).not.toHaveBeenCalled()

    await act(() => result.current.onSideQuestion("/btw what is this", [IMAGE]))

    expect(revealPanelTab).toHaveBeenCalledExactlyOnceWith("btw", "user")
    expect(bodiesOf("POST", "/threads/t-fork/send")).toEqual([{ text: sideQuestionText("what is this"), images: [IMAGE], mode: "prompt" }])
    expect(result.current.panel).not.toBeNull()
  })

  it.each([
    { failure: "the fork cannot be made", path: "/threads/t1/side-questions" },
    { failure: "the fork refuses the question", path: "/threads/t-fork/send" },
  ])("is reported as not sent when $failure", async ({ path }) => {
    answerFork(path)
    const { result } = renderHook(() => useThreadSideQuestion("t1"))

    await act(() => expect(result.current.onSideQuestion("/btw what is this", [IMAGE])).rejects.toThrow("The engine is down"))

    await waitFor(() => expect(result.current.panel).toBeNull())
  })
})

describe("reading earlier side questions", () => {
  let ask: (text: string) => Promise<void>

  function SideQuestionTab() {
    const { onSideQuestion, panel } = useThreadSideQuestion("t1")
    ask = (text) => onSideQuestion(text, [])
    return <>{panel}</>
  }

  const closeTab = () => fireEvent.click(screen.getByRole("button", { name: "Close tab" }))

  it("shows why they could not be read, until the tab is closed", async () => {
    answerFork(null, engineDown)
    render(<SideQuestionTab />)
    expect(await screen.findByRole("alert")).toHaveTextContent("The engine is down")

    closeTab()

    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("clears that reason too when the tab closes on a side question", async () => {
    answerFork(null, engineDown)
    render(<SideQuestionTab />)
    await screen.findByRole("alert")
    await act(() => ask("/btw why?"))

    closeTab()

    await waitFor(() => expect(screen.queryByRole("button", { name: "Close tab" })).toBeNull())
  })

  it("keeps a question asked while they are still being read", async () => {
    backend.threads.set("t-old", { summary: threadSummary("t-old"), items: [userItem("u1", "turn", sideQuestionText("old question"))] })
    let answerList = () => {}
    const listHeld = new Promise<void>((resolve) => { answerList = resolve })
    answerFork(null, () => listHeld.then(() => Response.json([threadSummary("t-old")])))
    render(<SideQuestionTab />)
    await act(() => ask("/btw new question"))

    answerList()
    act(() => FakeSocket.instances.at(-1)!.open())

    expect(await screen.findByText("Earlier (1)")).toBeTruthy()
    expect(screen.getByText("new question")).toBeTruthy()
  })
})

const fork = { threadId: "fork-1", createdAt: "2026-01-01T00:00:00Z" } as ThreadSummary

const user = (itemId: string, text: string): ThreadItem => ({ itemId, kind: "user", text, images: [], contextLabels: [] })
const assistant = (itemId: string, text: string): ThreadItem => ({ itemId, kind: "assistant", text })

function transcript(items: ThreadItem[], status: ThreadStatus = "idle", streaming: string | null = null): Transcript {
  return { items, status, dialog: null, streaming: streaming === null ? null : assistant("streaming", streaming) }
}

describe("parseSideQuestion", () => {
  it.each([
    ["/btw why?", "why?"],
    ["  /btw  two\nlines ", "two\nlines"],
    ["/btw", null],
    ["/btw-cancel 1", null],
    ["why?", null],
  ])("%j -> %j", (text, question) => {
    expect(parseSideQuestion(text)).toBe(question)
  })
})

describe("sideQuestionThread", () => {
  const inherited = [user("u0", "main question"), assistant("a0", "main answer")]

  it("reads only the marked exchanges, the history inherited from the thread left out", () => {
    const items = [...inherited, user("u1", sideQuestionText("why?")), assistant("a1", "because"), user("u2", sideQuestionText("and?")), assistant("a2", "more")]

    const thread = sideQuestionThread(fork, transcript(items), undefined, undefined)

    expect(thread).toMatchObject({ question: "why?", answer: "because", status: "done" })
    expect(thread?.followUps).toMatchObject([{ question: "and?", answer: "more", status: "done" }])
  })

  it.each([{ askedQuestion: undefined }, { askedQuestion: "why?" }])("reads a question led by the backend's reading note, asked as $askedQuestion", ({ askedQuestion }) => {
    const readingNote = "You are in the repository's main checkout `/repo`, which you can read but not change."
    const items = [user("u1", `${readingNote}\n\n${sideQuestionText("why?")}`), assistant("a1", "because")]

    const thread = sideQuestionThread(fork, transcript(items), askedQuestion, undefined)

    expect(thread).toMatchObject({ question: "why?", answer: "because", status: "done", followUps: [] })
  })

  it("takes no message that only mentions the mark inside a line for a question", () => {
    const items = [user("u1", `What does this do:\n\nthe text ${sideQuestionText("why?")}`), assistant("a1", "It marks a question")]

    expect(sideQuestionThread(fork, transcript(items), undefined, undefined)).toBeNull()
  })

  it("streams the running answer into the newest exchange", () => {
    const items = [user("u1", sideQuestionText("why?")), assistant("a1", "because"), user("u2", sideQuestionText("and?"))]

    const thread = sideQuestionThread(fork, transcript(items, "running", "partial"), undefined, undefined)

    expect(thread).toMatchObject({ answer: "because", status: "streaming" })
    expect(thread?.followUps).toMatchObject([{ answer: "partial", status: "streaming" }])
  })

  it("shows a just-asked question as streaming until its transcript holds it", () => {
    expect(sideQuestionThread(fork, transcript(inherited), "why?", undefined)).toMatchObject({ question: "why?", status: "streaming" })
  })

  it("marks a failed send as the newest exchange's error", () => {
    expect(sideQuestionThread(fork, undefined, "why?", "engine down")).toMatchObject({ status: "error", error: "engine down" })
  })

  it("has nothing to show for a fork without a question", () => {
    expect(sideQuestionThread(fork, transcript(inherited), undefined, undefined)).toBeNull()
  })
})
