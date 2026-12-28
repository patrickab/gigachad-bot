// A thread's UI-only parts: placed at their time, and re-read on `ui_parts_changed`.
// @vitest-environment node
import { act } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { ThreadSummary, TranscriptItem, UiPart } from "@/lib/domain/threads"
import { dropRestingThreads, liveThread } from "../liveThread"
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

function part(text: string, second: number): UiPart {
  return { callId: `mcp-${text}`, tool: "shell", at: at(second), content: text }
}

function processExitPart(second: number): UiPart {
  const content = { type: "processExit", process: "build", exit: "0", output: "ok" }
  return { callId: "terminal-exit", tool: "terminal", at: at(second), content }
}

/** Each item as its id, a UI-only part as `part:<content>`. */
function layout(items: ThreadItem[]): string[] {
  return items.map((item) => item.kind === "uiPart" ? `part:${String(item.content)}` : item.itemId)
}

describe("placing UI-only parts", () => {
  const items = [user("u1", 1), toolCall("c1", "call-1", 2), user("u2", 5)]

  it.each([
    { case: "between the items around its time", parts: [part("log", 3)], expected: ["u1", "c1", "part:log", "u2"] },
    { case: "before every item when earlier than all", parts: [part("early", 0)], expected: ["part:early", "u1", "c1", "u2"] },
    { case: "after every item when later than all", parts: [part("end", 9)], expected: ["u1", "c1", "u2", "part:end"] },
  ])("places a part $case", ({ parts, expected }) => {
    const state = withUiParts(loadThreadState(THREAD_ID, items, "idle"), THREAD_ID, parts)

    expect(layout(state.transcript.items)).toEqual(expected)
  })

  it("shows an ended process's part with its item, not on its own", () => {
    const exitItem: TranscriptItem = {
      id: "p1", turn: "t1", at: at(4), type: "context_injected", text: "build exited 0.", summary: "build exited 0", outcome: "success",
      source: { kind: "process", name: "build" }, react: true,
    }

    const state = withUiParts(loadThreadState(THREAD_ID, [exitItem], "idle"), THREAD_ID, [processExitPart(3)])

    expect(state.transcript.items).toMatchObject([{ kind: "contextInjected", processExit: { process: "build", exit: "0" } }])
  })

  it("keeps the items array while the streaming item is updated", () => {
    const answer = (text: string): TranscriptItem => ({ id: "a1", turn: "t1", at: at(6), type: "assistant", text })
    const parts = [part("exit", 3), part("log", 9)]
    const previous = withUiParts(loadThreadState(THREAD_ID, [...items, answer("He")], "running"), THREAD_ID, parts)
    expect(layout(previous.transcript.items)).toEqual(["u1", "c1", "part:exit", "u2", "part:log"])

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

  send(data: string) {
    const { type, threadId, cursor } = JSON.parse(data)
    if (type === "subscribe") this.frame({ type: "subscribed", threadId, resumed: cursor !== undefined })
  }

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
/** What the UI-only parts read waits for. */
let uiPartsGate: Promise<void> = Promise.resolve()

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const path = new URL(String(input)).pathname
  if (/\/threads\/[^/]+$/.test(path)) return jsonResponse(summary)
  if (path.endsWith("/items")) await itemsGate
  if (path.endsWith("/items")) return jsonResponse({ items: [user("u1", 1), toolCall("c1", "call-1", 2)] })
  if (path.endsWith("/checkpoints")) return jsonResponse([])
  if (path.endsWith("/ui-parts")) await uiPartsGate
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
  dropRestingThreads()
  storedParts = []
  itemsGate = Promise.resolve()
  uiPartsGate = Promise.resolve()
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

  it("counts them as loaded only once their read has answered", async () => {
    storedParts = [part("started", 3)]
    let openGate = () => {}
    uiPartsGate = new Promise((resolve) => { openGate = resolve })
    // A thread the page never held: one held before has been emptied, which also forgets its parts
    const { store, attach } = liveThread("unopened")
    releases.push(attach())
    FakeSocket.instances.at(-1)!.open()
    await vi.waitFor(() => expect(store.get().isLoaded).toBe(true))
    expect(store.get().hasLoadedUiParts).toBe(false)

    openGate()

    await vi.waitFor(() => expect(store.get().hasLoadedUiParts).toBe(true))
    expect(layout(store.get().thread.transcript.items)).toEqual(["u1", "c1", "part:started"])
  })

  it("reads them with the items and again on ui_parts_changed", async () => {
    storedParts = [part("started", 3)]
    releases.push(liveThread(THREAD_ID).attach())
    const socket = FakeSocket.instances.at(-1)!
    socket.open()
    await vi.waitFor(() => expect(liveLayout()).toEqual(["u1", "c1", "part:started"]))

    storedParts = [...storedParts, part("exited", 4)]
    socket.frame({ type: "ui_parts_changed", threadId: THREAD_ID })

    await vi.waitFor(() => expect(liveLayout()).toEqual(["u1", "c1", "part:started", "part:exited"]))
  })
})
