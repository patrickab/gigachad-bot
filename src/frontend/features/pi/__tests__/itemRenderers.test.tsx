// Tests of the cards Pi's custom messages show in a transcript: each reached through its registered renderer, then card by card.
import { fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { renderHarnessItem, type HarnessItem } from "@/features/threads/renderers"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { FACTORY_VIEWS } from "@/lib/client"
import "../BrainstormDiffNotice"
import "../FactoryNotices"
import { isSilentShellNotice } from "../ShellNotices"
import "../SubagentMessages"
import "../VideoPreview"
import { textOf } from "../renderers"
import type { CustomMessage } from "../types"
import { renderCustomMessageItem } from "./customMessageItem"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

const callFactory = vi.hoisted(() => vi.fn())
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  callFactory,
}))

const FALLBACK_TEXT = "fallback"
const SUBAGENT_NOTIFY: HarnessItem = {
  kind: "harness", itemId: "i1", harness: "pi", type: "custom/subagent-notify",
  payload: { content: "done", details: { runs: [{ agent: "scout", status: "done" }] } },
}

describe("Pi custom message renderers as thread item renderers", () => {
  it("renders a pi custom/subagent-notify item with its Pi renderer", () => {
    const { container } = render(<>{renderHarnessItem(SUBAGENT_NOTIFY, () => <p>{FALLBACK_TEXT}</p>)}</>)
    expect(screen.queryByText(FALLBACK_TEXT)).toBeNull()
    expect(container).not.toBeEmptyDOMElement()
  })

  it("shows which agents a settled background run had, how they ended and what it reported", () => {
    const details = { runs: [{ agent: "scout", status: "completed" }, { agent: "reviewer", status: "failed" }] }
    render(<>{renderHarnessItem({ ...SUBAGENT_NOTIFY, payload: { content: "Found **two** callers", details } }, () => <p>{FALLBACK_TEXT}</p>)}</>)
    expect(screen.getByText("scout, reviewer")).toBeTruthy()
    expect(screen.getByText("completed, failed")).toBeTruthy()
    expect(screen.getByText("two").closest("details")).toHaveTextContent("Found two callers")
  })

  it("leaves an item of another harness to the fallback", () => {
    render(<>{renderHarnessItem({ ...SUBAGENT_NOTIFY, harness: "codex" }, () => <p>{FALLBACK_TEXT}</p>)}</>)
    expect(screen.getByText(FALLBACK_TEXT)).toBeTruthy()
  })
})

describe("brainstorm diff notice", () => {
  const show = (details: unknown, content = "question-3 added") =>
    render(<>{renderCustomMessageItem({ role: "custom", customType: "brainstorm-diff", content, display: true, timestamp: 0, details } as CustomMessage, () => <p>raw text</p>)}</>)

  it("shows a collapsed card that opens to the rows and text", () => {
    show({ repo: "gigachad-bot", logs: { plan: { from_seq: 2, to_seq: 4 }, question: { from_seq: 3, to_seq: 5 } } })
    const card = screen.getByRole("button", { name: "Received: question, plan" })
    expect(screen.queryByText("question-3 added")).toBeNull()
    fireEvent.click(card)
    expect(screen.getByText("seq 3 → 5")).toBeTruthy()
    expect(screen.getByText("seq 2 → 4")).toBeTruthy()
    expect(screen.getByText("question-3 added")).toBeTruthy()
  })

  it("names and lists only the records whose range advanced", () => {
    const unchanged = { from_seq: 0, to_seq: 0 }
    const logs = {
      idea: unchanged, question: { from_seq: 1, to_seq: 2 }, decision: unchanged, plan: unchanged,
      specification: unchanged, point: unchanged, feedback: unchanged,
    }
    show({ repo: "r", logs })
    fireEvent.click(screen.getByRole("button", { name: "Received: question" }))
    expect(screen.getByText("seq 1 → 2")).toBeTruthy()
    expect(screen.queryByText("seq 0 → 0")).toBeNull()
  })

  it.each([
    undefined,
    { repo: 1, logs: {} },
    { repo: "r", logs: {} },
    { repo: "r", logs: { nonsense: { from_seq: 1, to_seq: 2 }, idea: { from_seq: "1", to_seq: 2 } } },
    { repo: "r", logs: { idea: { from_seq: 3, to_seq: 3 } } },
  ])("falls back for malformed details or no advanced range %#", (details) => {
    show(details)
    expect(screen.getByText("raw text")).toBeTruthy()
    expect(screen.queryByRole("button")).toBeNull()
  })
})

describe("subagent message cards", () => {
  const show = (message: CustomMessage) => render(<>{renderCustomMessageItem(message, () => <p>raw text</p>)}</>)

  it("folds an intercom message to its sender and first line", () => {
    show({
      role: "custom", customType: "intercom_message", display: true, timestamp: 1,
      content: "**From subagent-control** (/x)\n\nlong raw text",
      details: { from: { name: "subagent-control" }, message: { content: { text: "Subagent needs attention: worker\nRun: 1" } } },
    })
    expect(screen.getByText("subagent-control")).toBeInTheDocument()
    expect(screen.getByText("Subagent needs attention: worker")).toBeInTheDocument()
    expect(screen.queryByText(/long raw text/)).toBeNull()
  })
})

describe("interactive-shell notices", () => {
  const notice = (details: unknown): CustomMessage => ({ role: "custom", customType: "interactive-shell-transfer", content: "Session w completed. Full output: /x.log", display: true, details } as CustomMessage)
  const show = (details: unknown) => render(<>{renderCustomMessageItem(notice(details), () => <p>raw text</p>)}</>)

  it("leaves a session that ended well out of the transcript, a failed or unreadable one in", () => {
    expect(isSilentShellNotice(notice({ sessionId: "wait-w1", duration: "4m 24s", exitCode: 0 }))).toBe(true)
    expect(isSilentShellNotice(notice({ sessionId: "build", exitCode: 2 }))).toBe(false)
    expect(isSilentShellNotice(notice(undefined))).toBe(false)
  })

  it("names a failed session's exit code", () => {
    show({ sessionId: "build", duration: "2s", exitCode: 2 })
    expect(screen.getByText("build failed (exit 2) · 2s")).toBeTruthy()
  })

  it("keeps the text of a notice it cannot read", () => {
    show(undefined)
    expect(screen.getByText("raw text")).toBeTruthy()
  })
})

describe("video-preview card", () => {
  const facts = { path: ".pi/pastes/20261119-120000-clip.mp4", durationSeconds: 3, width: 320, height: 240, fps: 25 }
  const frame = (seconds: number) => ({ seconds, image: { data: `frame${seconds}`, mimeType: "image/jpeg" } })
  const video = { ...facts, frames: [frame(0), frame(62.5)] }

  const preview = (details: unknown): CustomMessage => ({ role: "custom", customType: "video-preview", content: "Video preview: clip", display: true, details, timestamp: 2 })
  const show = (message: CustomMessage) => render(<>{renderCustomMessageItem(message, () => <p>{textOf(message.content)}</p>)}</>)

  it("shows each frame with its time and the metadata from the message's details", () => {
    show(preview({ videos: [video] }))
    expect(screen.getByRole("img", { name: `${video.path} at 0:00.0` })).toHaveAttribute("src", "data:image/jpeg;base64,frame0")
    expect(screen.getByRole("img", { name: `${video.path} at 1:02.5` })).toBeInTheDocument()
    expect(screen.getByText("1:02.5")).toBeInTheDocument()
    expect(screen.getByText("20261119-120000-clip.mp4 · 3.0 s · 320×240 · 25 fps")).toBeInTheDocument()
    expect(screen.queryByText("Video preview: clip")).toBeNull()
  })

  it("shows the single frame grid older sessions stored", () => {
    show(preview({ videos: [{ ...facts, columns: 4, rows: 3, image: { data: "grid", mimeType: "image/png" } }] }))
    expect(screen.getByRole("img", { name: `Frames of ${facts.path}` })).toHaveAttribute("src", "data:image/png;base64,grid")
  })

  it("falls back to the message text without usable details", () => {
    show(preview({ videos: [{ path: "x" }] }))
    expect(screen.getByText("Video preview: clip")).toBeInTheDocument()
    expect(screen.queryByRole("img")).toBeNull()
  })
})

describe("factory syncs", () => {
  const MERGED = "The commits a1..b2 of your source branch were merged into your branch; they change files your work touches or imports."
  const CHANGED = "Changed files that matter to your work:\n- a.ts\n- b.ts\n\nCommits on them:\n- fix: c\n\nDiff:\n- d"
  const CONFLICT = "`master` moved, and this worktree conflicts with it in `a.ts`. Resolve this first."
  const show = (content: string) =>
    render(<>{renderCustomMessageItem({ role: "custom", customType: "factory-sync", content, display: true, timestamp: 0 } as CustomMessage, () => <p>raw text</p>)}</>)

  it("shows one line, the agent's text only when opened", () => {
    show(`${MERGED}\n\n${CHANGED}`)
    expect(screen.queryByText(/source branch/)).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "New changes were merged into this work: 2 related files" }))
    expect(screen.getByText(/source branch/)).toBeTruthy()
  })

  it("does not take a diff that speaks of conflicts for one", () => {
    show(`${MERGED}\n\n${CHANGED}\n${CONFLICT}\nConflicts: these files`)
    expect(screen.getByRole("button", { name: /^New changes were merged/ })).toBeTruthy()
  })

  it.each([
    ["the worktree's conflict", `${CONFLICT}\n\n${MERGED}\n\n${CHANGED}`],
    ["a task's conflict", `${MERGED}\n\nConflicts: these files hold conflict markers.\n- a.ts`],
  ])("names %s", (_, content) => {
    show(content)
    expect(screen.getByRole("button", { name: "New changes conflict with this work, the agent resolves them" })).toBeTruthy()
  })
})

describe("factory notices", () => {
  const showCard = (card: Record<string, unknown>) =>
    render(<>{renderCustomMessageItem({ role: "custom", customType: "factory-notice", content: `factory: ${card.title}`, display: true, timestamp: 0, details: { key: `wave:${card.id}`, card } } as CustomMessage, () => <p>raw text</p>)}</>)

  const QUESTION_CARD = { v: 1, kind: "wave", tone: "attention", title: "the orchestrator asks", id: "abcd1234", text: "Which route?", rows: [{ label: "next", text: "waves.message" }] }

  const show = (content: string) =>
    render(<>{renderCustomMessageItem({ role: "custom", customType: "factory-notice", content, display: true, timestamp: 0 } as CustomMessage, () => <p>raw text</p>)}</>)

  it("shows the first line, the rest only when opened", () => {
    show("factory: wave board/w4 was rejected\nwave 2a9081c8  rejected\n  major  a.ts:1  broken")
    const row = screen.getByRole("button", { name: "wave board/w4 was rejected" })
    expect(screen.queryByText(/major/)).toBeNull()
    fireEvent.click(row)
    expect(screen.getByText(/major a\.ts:1 broken/)).toBeTruthy()
  })

  it("keeps a one-line notice as one line and an empty one as its text", () => {
    show("factory: wave x was merged")
    expect(screen.getByText("wave x was merged")).toBeTruthy()
    expect(screen.queryByRole("button")).toBeNull()
    show("")
    expect(screen.getByText("raw text")).toBeTruthy()
  })

  describe("answering the orchestrator", () => {
    beforeEach(() => callFactory.mockReset())

    const answer = (text: string) => {
      fireEvent.click(screen.getByRole("button", { name: "Answer the orchestrator" }))
      const input = screen.getByRole("textbox", { name: "Answer" })
      fireEvent.change(input, { target: { value: text } })
      fireEvent.keyDown(input, { key: "Enter" })
    }

    it("sends waves.message and shows the answer", async () => {
      callFactory.mockResolvedValueOnce({})
      showCard(QUESTION_CARD)
      answer("use the old route")
      expect(await screen.findByText("answered: use the old route")).toBeTruthy()
      expect(callFactory).toHaveBeenCalledWith("waves.message", { id: "abcd1234", text: "use the old route" })
      expect(screen.queryByRole("textbox", { name: "Answer" })).toBeNull()
    })

    it("reads the shown waves again, without waiting for a notice", async () => {
      callFactory.mockResolvedValue({ waveRows: [], activeAgents: [], cost: null, brainstormRef: null })
      const waveReads = () => callFactory.mock.calls.filter(([action]) => action === "waves.list").length
      const reader = renderHook(() => useFactoryRead(FACTORY_VIEWS.sessionWork.waves("session-1")))
      await waitFor(() => expect(reader.result.current.answer).toBeDefined())
      showCard(QUESTION_CARD)
      answer("use the old route")
      await waitFor(() => expect(waveReads()).toBe(2))
    })

    it("keeps the text and shows the error when sending fails", async () => {
      callFactory.mockRejectedValueOnce(new Error("wave abcd1234 is merged"))
      showCard(QUESTION_CARD)
      answer("use the old route")
      expect(await screen.findByText("wave abcd1234 is merged")).toBeTruthy()
      expect((screen.getByRole("textbox", { name: "Answer" }) as HTMLInputElement).value).toBe("use the old route")
    })

    it("offers no answer on another wave card", () => {
      showCard({ v: 1, kind: "wave", tone: "quiet", title: "wave ui/2 was merged", id: "abcd1234", rows: [{ label: "state", text: "merged" }] })
      expect(screen.queryByRole("button", { name: "Answer the orchestrator" })).toBeNull()
    })
  })
})
