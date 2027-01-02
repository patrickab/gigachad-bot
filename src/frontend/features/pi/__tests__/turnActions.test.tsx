// Tests of the go-back and edit actions of a thread's turns, with the backend faked.
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react"
import { useThreadCapabilities, useThreadSelector } from "@/features/threads/useThread"
import type { Capability, TranscriptItem } from "@/lib/domain/threads"
import { ThreadTranscript, type ThreadTurnActions, type UserItem } from "../ThreadTranscript"
import { useThreadTurnActions } from "../useThreadTurnActions"
import { backend, bodiesOf, installFakeThreadBackend, resetFakeThreadBackend, socket } from "@/__tests__/threadBackend"
import { assistantItem, threadSummary, userItem } from "@/__tests__/threadFixtures"

const AT = "2026-01-01T00:00:00Z"
const IMAGE_BYTES = "png-bytes"
const fileLinks = { base: "/w/repo", open: () => {} }

function harnessWith(capabilities: Capability[]) {
  return { id: "pi-bare", label: "Pi", capabilities, available: true, models: [] }
}

function promptWithImage(id: string, turn: string, text: string): TranscriptItem {
  return { id, turn, at: AT, type: "user", content: [{ type: "text", text }, { type: "image", image: { id: "img-1", mimeType: "image/png" } }] }
}

function ThreadTurns({ threadId }: { threadId: string }) {
  const transcript = useThreadSelector(threadId, (state) => state.thread.transcript)
  const turnActions = useThreadTurnActions(threadId)
  return <ThreadTranscript transcript={transcript} fileLinks={fileLinks} turnActions={turnActions} />
}

const THREE_TURNS: TranscriptItem[] = [
  promptWithImage("u1", "turn-1", "first"), assistantItem("a1", "turn-1", "one"),
  userItem("u2", "turn-2", "second"), assistantItem("a2", "turn-2", "two"),
  userItem("u3", "turn-3", "third"), assistantItem("a3", "turn-3", "three"),
]

/** The transcript of thread `t1` with settled turns, its harness having `capabilities`. */
async function renderThread(capabilities: Capability[], items = THREE_TURNS) {
  backend.harnesses = [harnessWith(capabilities)]
  backend.threads.set("t1", {
    summary: threadSummary("t1"),
    items,
  })
  render(<ThreadTurns threadId="t1" />)
  socket()
  await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).toHaveLength(1))
  await waitFor(() => expect(screen.getAllByText(/first|second|third/).length).toBeGreaterThan(0))
}

const GO_BACK = "Go back to this point"

/** The turn that `promptId` opened, its card opened when collapsed. */
function turnElement(promptId: string, prompt: string) {
  const header = screen.queryByRole("button", { name: prompt })
  if (header) fireEvent.click(header)
  return within(document.querySelector<HTMLElement>(`[data-turn-key="${promptId}"]`)!)
}

function questionActions(promptId: string, prompt: string) {
  return turnElement(promptId, prompt).getByRole("group", { name: "Question actions" })
}

async function pressGoBack(promptId: string, prompt: string) {
  fireEvent.click(await waitFor(() => turnElement(promptId, prompt).getByRole("button", { name: GO_BACK })))
}

/** Presses the action `label` once the capabilities offer it. */
async function pressAction(promptId: string, prompt: string, label: string) {
  const button = await waitFor(() => within(questionActions(promptId, prompt)).getByRole("button", { name: label }))
  fireEvent.click(button)
}

function editTo(text: string) {
  const editor = screen.getByRole("textbox", { name: "Edit question" })
  fireEvent.change(editor, { target: { value: text } })
  fireEvent.keyDown(editor, { key: "Enter" })
}

let threadBackendFetch: typeof fetch
beforeAll(() => {
  installFakeThreadBackend()
  threadBackendFetch = vi.mocked(fetch).getMockImplementation()!
})

describe("thread turn actions", () => {
  beforeEach(() => {
    vi.mocked(fetch).mockImplementation(async (input, init) => {
      const isImage = new URL(String(input)).pathname.endsWith("/threads/t1/images/img-1")
      return isImage ? new Response(IMAGE_BYTES, { headers: { "Content-Type": "image/png" } }) : threadBackendFetch(input, init)
    })
  })
  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
    vi.mocked(fetch).mockImplementation(threadBackendFetch)
  })

  it("edits the first turn in place after naming the later turns, restoring files, then sends the text and images", async () => {
    await renderThread(["checkpoints", "fileRestore"])

    await pressAction("u1", "first", "Edit message")
    editTo("first, edited")
    expect(screen.getByText("The edit also removes the 2 later turns.")).toBeTruthy()
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Edit" })) })

    await waitFor(() => expect(bodiesOf("POST", "/threads/t1/send")).toHaveLength(1))
    expect(bodiesOf("POST", "/threads/t1/remove-turn")).toEqual([{ turn: "turn-1", restoreFiles: true }])
    expect(bodiesOf("POST", "/threads/t1/send")).toEqual([{ text: "first, edited", images: [{ mimeType: "image/png", data: btoa(IMAGE_BYTES) }], mode: "prompt", message_key: expect.any(String) }])
    const removedBeforeSent = backend.requests.findIndex((request) => request.path.endsWith("/remove-turn")) < backend.requests.findIndex((request) => request.path.endsWith("/send"))
    expect(removedBeforeSent).toBe(true)
    expect(bodiesOf("POST", "/threads")).toEqual([])
  })

  it("goes back to a turn in the same thread by removing every later turn but no file change, once confirmed", async () => {
    await renderThread(["checkpoints", "fileRestore"])

    await pressGoBack("u1", "first")
    expect(screen.getByText(/removes the 2 later turns from this session/)).toBeTruthy()
    expect(bodiesOf("POST", "/threads/t1/remove-turn")).toEqual([])
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Remove" })) })

    await waitFor(() => expect(bodiesOf("POST", "/threads/t1/remove-turn")).toEqual([{ turn: "turn-2", restoreFiles: false }]))
    expect(bodiesOf("POST", "/threads/t1/fork")).toEqual([])
  })

  it("offers no way back to the last turn, which has none after it", async () => {
    await renderThread(["checkpoints"])
    await waitFor(() => expect(turnElement("u2", "second").getByRole("button", { name: GO_BACK })).toBeTruthy())

    expect(turnElement("u3", "third").queryByRole("button", { name: GO_BACK })).toBeNull()
  })

  it("offers no way back into a turn that a later prompt steered, which would be removed whole", async () => {
    await renderThread(["checkpoints"], [
      userItem("u1", "turn-1", "first"), assistantItem("a1", "turn-1", "one"),
      userItem("u2", "turn-1", "second"), assistantItem("a2", "turn-1", "two"),
      userItem("u3", "turn-2", "third"), assistantItem("a3", "turn-2", "three"),
    ])
    await waitFor(() => expect(turnElement("u2", "second").getByRole("button", { name: GO_BACK })).toBeTruthy())

    expect(turnElement("u1", "first").queryByRole("button", { name: GO_BACK })).toBeNull()
  })

  it("offers no way back when the next prompt steered a turn that a wake had started in the same card", async () => {
    await renderThread(["checkpoints"], [
      userItem("u1", "turn-1", "first"), assistantItem("a1", "turn-1", "one"), assistantItem("a2", "turn-2", "woken"),
      userItem("u2", "turn-2", "second"), assistantItem("a3", "turn-2", "two"),
      userItem("u3", "turn-3", "third"), assistantItem("a4", "turn-3", "three"),
    ])
    await waitFor(() => expect(turnElement("u2", "second").getByRole("button", { name: GO_BACK })).toBeTruthy())

    expect(turnElement("u1", "first").queryByRole("button", { name: GO_BACK })).toBeNull()
  })
})

describe("useThreadTurnActions", () => {
  const FIRST_PROMPT: UserItem = { kind: "user", itemId: "u1", turnId: "turn-1", text: "first", images: [], contextLabels: [] }

  /** The turn actions of thread `t1` once its harness, having `capabilities` (not empty), is read. */
  async function turnActionsWith(capabilities: Capability[]) {
    backend.harnesses = [harnessWith(capabilities)]
    backend.threads.set("t1", {
      summary: threadSummary("t1"),
      items: [userItem("u1", "turn-1", "first"), assistantItem("a1", "turn-1", "one"), userItem("u2", "turn-2", "second"), assistantItem("a2", "turn-2", "two")],
    })
    const { result } = renderHook(() => ({ actions: useThreadTurnActions("t1"), capabilities: useThreadCapabilities("t1") }))
    socket()
    await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).toHaveLength(1))
    await waitFor(() => expect(bodiesOf("GET", "/threads/t1/items")).toHaveLength(1))
    // Until the harness is read the hook answers as for one without capabilities
    await waitFor(() => expect(result.current.capabilities.size).toBe(capabilities.length))
    return () => result.current.actions
  }

  async function edit(actions: ThreadTurnActions) {
    await act(async () => { await actions.onEdit!(FIRST_PROMPT, "first, edited") })
  }

  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
  })

  it("edits without restoring files when the harness has checkpoints but no fileRestore", async () => {
    const currentActions = await turnActionsWith(["checkpoints"])
    await waitFor(() => expect(currentActions().onEdit).toBeDefined())

    await edit(currentActions())

    const removeBodies = bodiesOf("POST", "/threads/t1/remove-turn")
    expect(removeBodies).toEqual([{ turn: "turn-1", restoreFiles: false }])
  })

  it("offers nothing when the harness has no checkpoints", async () => {
    const currentActions = await turnActionsWith(["fileRestore"])

    expect(currentActions()).toEqual({})
  })
})
