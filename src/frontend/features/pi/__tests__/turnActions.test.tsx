// Tests of a thread's turn actions as the transcript offers them: edit and delete through `removeTurn`, their confirmations
// counting the later turns, and neither without the harness's `checkpoints`, files restored only with `fileRestore`. The backend is `fakeThreadBackend`, the hook and the
// transcript are the real ones.
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react"
import { useThreadCapabilities, useThreadSelector } from "@/features/threads/useThread"
import { resetResources } from "@/lib/client"
import type { Capability, TranscriptItem } from "@/lib/domain/threads"
import { ThreadTranscript, type ThreadTurnActions, type UserItem } from "../ThreadTranscript"
import { useThreadTurnActions } from "../useThreadTurnActions"
import { assistantItem, backend, bodiesOf, installFakeThreadBackend, resetFakeThreadBackend, socket, threadSummary, userItem } from "./fakeThreadBackend"

const AT = "2026-01-01T00:00:00Z"
const IMAGE_BYTES = "png-bytes"
const fileLinks = { base: "/w/repo", open: () => {} }

function harnessWith(capabilities: Capability[]) {
  return { id: "pi-bare", label: "Pi", capabilities, available: true, models: [] }
}

/** A prompt carrying an image, as the engine stores it. */
function promptWithImage(id: string, turn: string, text: string): TranscriptItem {
  return { id, turn, at: AT, type: "user", content: [{ type: "text", text }, { type: "image", image: { id: "img-1", mimeType: "image/png" } }] }
}

function ThreadTurns({ threadId }: { threadId: string }) {
  const transcript = useThreadSelector(threadId, (state) => state.thread.transcript)
  const turnActions = useThreadTurnActions(threadId, vi.fn())
  return <ThreadTranscript transcript={transcript} fileLinks={fileLinks} turnActions={turnActions} />
}

/** Thread `t1` with three settled turns, its harness having `capabilities`, rendered once its turns show. */
async function renderThread(capabilities: Capability[]) {
  backend.harnesses = [harnessWith(capabilities)]
  backend.threads.set("t1", {
    summary: threadSummary("t1"),
    items: [
      promptWithImage("u1", "turn-1", "first"), assistantItem("a1", "turn-1", "one"),
      userItem("u2", "turn-2", "second"), assistantItem("a2", "turn-2", "two"),
      userItem("u3", "turn-3", "third"), assistantItem("a3", "turn-3", "three"),
    ],
  })
  render(<ThreadTurns threadId="t1" />)
  socket()
  await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).toHaveLength(1))
  await waitFor(() => expect(screen.getAllByText(/first|second|third/).length).toBeGreaterThan(0))
}

/** The question actions of the turn opened by user item `promptId` with text `prompt`, opening its card when collapsed. */
function questionActions(promptId: string, prompt: string) {
  const header = screen.queryByRole("button", { name: prompt })
  if (header) fireEvent.click(header)
  const turn = document.querySelector<HTMLElement>(`[data-turn-key="${promptId}"]`)!
  return within(turn).getByRole("group", { name: "Question actions" })
}

/** Press the action `label` of the turn opened by `promptId`, once the capabilities offer it. */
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
    resetResources()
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
    expect(bodiesOf("POST", "/threads/t1/remove-turn")).toEqual([{ turn: "turn-1", dryRun: false, restoreFiles: true }])
    expect(bodiesOf("POST", "/threads/t1/send")).toEqual([{ text: "first, edited", images: [{ mimeType: "image/png", data: btoa(IMAGE_BYTES) }], mode: "prompt" }])
    const removedBeforeSent = backend.requests.findIndex((request) => request.path.endsWith("/remove-turn")) < backend.requests.findIndex((request) => request.path.endsWith("/send"))
    expect(removedBeforeSent).toBe(true)
    expect(bodiesOf("POST", "/threads")).toEqual([])
  })

  it("offers no edit when the harness has no checkpoints", async () => {
    await renderThread([])

    await waitFor(() => expect(bodiesOf("GET", "/threads/t1/items")).toHaveLength(1))
    fireEvent.click(await screen.findByRole("button", { name: "first" }))
    expect(screen.getAllByRole("button", { name: "Collapse question and answer" }).length).toBeGreaterThan(0)
    expect(screen.queryByRole("button", { name: "Edit message" })).toBeNull()
  })
})

describe("useThreadTurnActions", () => {
  const FIRST_PROMPT: UserItem = { kind: "user", itemId: "u1", turnId: "turn-1", text: "first", images: [], contextLabels: [] }

  /** The turn actions of thread `t1` (two settled turns) once its harness, having `capabilities` (not empty), is read. */
  async function turnActionsWith(capabilities: Capability[]) {
    backend.harnesses = [harnessWith(capabilities)]
    backend.threads.set("t1", {
      summary: threadSummary("t1"),
      items: [userItem("u1", "turn-1", "first"), assistantItem("a1", "turn-1", "one"), userItem("u2", "turn-2", "second"), assistantItem("a2", "turn-2", "two")],
    })
    const { result } = renderHook(() => ({ actions: useThreadTurnActions("t1", vi.fn()), capabilities: useThreadCapabilities("t1") }))
    socket()
    await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).toHaveLength(1))
    await waitFor(() => expect(bodiesOf("GET", "/threads/t1/items")).toHaveLength(1))
    // Before the catalog is applied the hook already answers as for a harness without capabilities
    await waitFor(() => expect(result.current.capabilities.size).toBe(capabilities.length))
    return () => result.current.actions
  }

  async function edit(actions: ThreadTurnActions) {
    await act(async () => { await actions.onEdit!(FIRST_PROMPT, "first, edited") })
  }

  beforeEach(() => resetResources())
  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
  })

  it("edits without restoring files when the harness has checkpoints but no fileRestore", async () => {
    const currentActions = await turnActionsWith(["checkpoints"])
    await waitFor(() => expect(currentActions().onEdit).toBeDefined())

    await edit(currentActions())

    const removeBodies = bodiesOf("POST", "/threads/t1/remove-turn")
    expect(removeBodies).toEqual([{ turn: "turn-1", dryRun: false, restoreFiles: false }])
  })

  it("offers only fork when the harness has no checkpoints", async () => {
    const currentActions = await turnActionsWith(["fileRestore"])

    expect(Object.keys(currentActions())).toEqual(["onFork"])
  })
})
