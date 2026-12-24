// A thread's UI-only parts: placed after their tool call, else at their time, and re-read on `ui_parts_changed`.
// @vitest-environment node
import { act } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { ThreadSummary, TranscriptItem, UiPart } from "@/lib/domain/threads"
import { liveThread } from "../liveThread"
import { applyThreadEvents, loadThreadState, withUiParts } from "../transcript"
import type { ThreadItem } from "../threadTypes"

const THREAD_ID = "t"

function at(second: number): string {
  return `2026-01-01T00:00:${String(second).padStart(2, "0")}Z`
}

function user(id: string, second: number): TranscriptItem {
  return { id, turn: "t1", at: at(second), type: "user", content: [{ type: "text", text: id }] }
}

function toolCall(id: string, callId: string, second: number): TranscriptItem {
  return { id, turn: "t1", at: at(second), type: "tool_call", callId, name: "terminal", input: {} }
}

function part(text: string, second: number, toolCallId: string | null = null): UiPart {
  return { callId: `mcp-${text}`, tool: "shell", toolCallId, at: at(second), content: text }
}

/** Each item as its id, a UI-only part as `part:<content>`. */
function layout(items: ThreadItem[]): string[] {
  return items.map((item) => item.kind === "uiPart" ? `part:${String(item.content)}` : item.itemId)
}

describe("placing UI-only parts", () => {
  const items = [user("u1", 1), toolCall("c1", "call-1", 2), user("u2", 5)]

  it.each([
    { case: "after its tool call, whatever its time", parts: [part("log", 9, "call-1")], expected: ["u1", "c1", "part:log", "u2"] },
    { case: "at its time without a tool call", parts: [part("exit", 3)], expected: ["u1", "c1", "part:exit", "u2"] },
    { case: "at its time when its tool call is unknown", parts: [part("late", 0, "call-9")], expected: ["part:late", "u1", "c1", "u2"] },
    { case: "after every item when later than all", parts: [part("end", 9)], expected: ["u1", "c1", "u2", "part:end"] },
  ])("places a part $case", ({ parts, expected }) => {
    const state = withUiParts(loadThreadState(THREAD_ID, items, "idle"), THREAD_ID, parts)

    expect(layout(state.transcript.items)).toEqual(expected)
  })

  it("leaves out the exit output of background processes that earlier genai-hosts stored", () => {
    const exitPart = { ...part("exit", 3), tool: "terminal" }
    const state = withUiParts(loadThreadState(THREAD_ID, items, "idle"), THREAD_ID, [exitPart, part("log", 4)])

    expect(layout(state.transcript.items)).toEqual(["u1", "c1", "part:log", "u2"])
  })

  it("moves a part behind its tool call once the call arrives", () => {
    const withPart = withUiParts(loadThreadState(THREAD_ID, [user("u1", 1)], "idle"), THREAD_ID, [part("log", 0, "call-1")])
    expect(layout(withPart.transcript.items)).toEqual(["part:log", "u1"])

    const withCall = withUiParts(loadThreadState(THREAD_ID, [user("u1", 1), toolCall("c1", "call-1", 2)], "idle"), THREAD_ID, withPart.uiParts)

    expect(layout(withCall.transcript.items)).toEqual(["u1", "c1", "part:log"])
  })

  it("keeps the items array while the streaming item is updated", () => {
    const answer = (text: string): TranscriptItem => ({ id: "a1", turn: "t1", at: at(6), type: "assistant", text })
    const parts = [part("log", 9, "call-1"), part("exit", 3)]
    const previous = withUiParts(loadThreadState(THREAD_ID, [...items, answer("He")], "running"), THREAD_ID, parts)
    expect(layout(previous.transcript.items)).toEqual(["u1", "c1", "part:log", "part:exit", "u2"])

    const next = applyThreadEvents(previous, THREAD_ID, [
      { type: "item.updated", item: answer("Hello"), cursor: "c1", session: THREAD_ID, at: at(7) },
    ])

    expect(next.transcript.streaming).toMatchObject({ text: "Hello" })
    expect(next.transcript.items).toBe(previous.transcript.items)
  })
})

/** The backend's end of the page's socket. */
class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = 0
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: ((event: { reason: string }) => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send() {}

  close() {}

  open() {
    this.readyState = FakeSocket.OPEN
    act(() => this.onopen?.())
  }

  frame(frame: object) {
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }
}

const summary: ThreadSummary = {
  threadId: THREAD_ID, title: null, cwd: "/w", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
  createdAt: at(0), updatedAt: at(0), status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
}

/** The backend's stored UI-only parts of the thread. */
let storedParts: UiPart[] = []
/** What the items read waits for. */
let itemsGate: Promise<void> = Promise.resolve()

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const path = new URL(String(input)).pathname
  if (path.endsWith(`/threads/${THREAD_ID}`)) return jsonResponse(summary)
  if (path.endsWith("/items")) await itemsGate
  if (path.endsWith("/items")) return jsonResponse({ items: [user("u1", 1), toolCall("c1", "call-1", 2)] })
  if (path.endsWith("/checkpoints")) return jsonResponse([])
  if (path.endsWith("/ui-parts")) return jsonResponse({ parts: storedParts })
  if (path.endsWith("/pending")) return jsonResponse([])
  if (path.endsWith("/tool-status")) return jsonResponse({ lines: [] })
  throw new Error(`Unexpected request ${path}`)
}

function liveLayout(): string[] {
  return layout(liveThread(THREAD_ID).store.get().thread.transcript.items)
}

const releases: (() => void)[] = []

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  // The platform's online and focus signals listen on both, the only DOM a live thread needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

afterEach(() => {
  releases.splice(0).forEach((release) => release())
  storedParts = []
  itemsGate = Promise.resolve()
})

describe("a live thread's UI-only parts", () => {
  it("never shows them alone while the first load still reads the items", async () => {
    storedParts = [part("started", 3)]
    let openGate = () => {}
    itemsGate = new Promise((resolve) => { openGate = resolve })
    const layouts: string[][] = []
    releases.push(liveThread(THREAD_ID).store.subscribe(() => layouts.push(liveLayout())))
    releases.push(liveThread(THREAD_ID).attach())
    FakeSocket.instances.at(-1)!.open()
    await new Promise((resolve) => setTimeout(resolve, 20))
    openGate()

    await vi.waitFor(() => expect(liveLayout()).toEqual(["u1", "c1", "part:started"]))
    expect(layouts).not.toContainEqual(["part:started"])
  })

  it("reads them with the items and again on ui_parts_changed", async () => {
    storedParts = [part("started", 3, "call-1")]
    releases.push(liveThread(THREAD_ID).attach())
    const socket = FakeSocket.instances.at(-1)!
    socket.open()
    await vi.waitFor(() => expect(liveLayout()).toEqual(["u1", "c1", "part:started"]))

    storedParts = [...storedParts, part("exited", 4)]
    socket.frame({ type: "ui_parts_changed", threadId: THREAD_ID })

    await vi.waitFor(() => expect(liveLayout()).toEqual(["u1", "c1", "part:started", "part:exited"]))
  })
})
