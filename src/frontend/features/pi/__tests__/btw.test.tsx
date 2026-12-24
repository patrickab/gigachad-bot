// Tests of the `/btw` side questions: their panel, and what a question sent to a fork carries and reports.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { BtwPanel } from "../BtwPanel"
import { sideQuestionText, type BtwThread } from "../btw"
import { useThreadSideQuestion } from "../useThreadSideQuestion"
import { backend, bodiesOf, installFakeThreadBackend, resetFakeThreadBackend, threadSummary } from "./fakeThreadBackend"

vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <div>{content}</div> }))

vi.mock("@/features/editor/FilePanel", () => ({ useOpenFile: () => () => {}, PinnedPanel: () => null }))

const thread = (over: Partial<BtwThread> = {}): BtwThread => ({ id: "btw-1", question: "why?", answer: "because", status: "done", followUps: [], createdAt: "2026-01-01T00:00:00Z", ...over })

afterEach(cleanup)

describe("BtwPanel", () => {
  const actions = () => ({ followUp: vi.fn(), cancel: vi.fn(), dismiss: vi.fn() })

  it("shows the newest thread, follows up with Enter, closes with Esc and x", () => {
    const a = actions()
    render(<BtwPanel threads={[thread({ id: "old", question: "older q" }), thread({ id: "btw-2", question: "newest q", followUps: [{ question: "and?", answer: "more", status: "done", createdAt: "t" }] })]} actions={a} />)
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

describe("a /btw question with an image", () => {
  const IMAGE = { mimeType: "image/png", data: btoa("frog") }

  /** Answer `POST path` with a failure, or the side-question route with fork `t-fork`; the rest goes to the fake backend. */
  function answerFork(failingPath: string | null) {
    installFakeThreadBackend()
    const threadBackend = vi.mocked(fetch).getMockImplementation()!
    vi.mocked(fetch).mockImplementation(async (input, init) => {
      const path = new URL(String(input)).pathname.replace(/^.*\/api/, "")
      if (init?.method === "POST" && path === failingPath) return Response.json({ detail: "The engine is down" }, { status: 503 })
      if (init?.method === "POST" && path === "/threads/t1/side-questions") return Response.json(threadSummary("t-fork"))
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

  it("reaches the fork with the image", async () => {
    answerFork(null)
    const { result } = renderHook(() => useThreadSideQuestion("t1"))

    await act(() => result.current.onSideQuestion("/btw what is this", [IMAGE]))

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
