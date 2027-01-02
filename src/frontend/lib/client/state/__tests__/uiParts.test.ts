// A thread's UI-only parts: placed at their time, and re-read on `ui_parts_changed`.
// @vitest-environment node
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { addThread, holdAnswers, installFakeThreadBackend, resetFakeThreadBackend, socket } from "@/__tests__/threadBackend"
import type { TranscriptItem, UiPart } from "@/lib/domain/threads"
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

/** A thread with two items and one UI-only part later than both. */
function addStartedThread(threadId: string) {
  return addThread(threadId, { items: [user("u1", 1), toolCall("c1", "call-1", 2)], uiParts: [part("started", 3)] })
}

function liveLayout(): string[] {
  return layout(liveThread(THREAD_ID).store.get().thread.transcript.items)
}

const releases: (() => void)[] = []

beforeAll(() => installFakeThreadBackend())

afterEach(() => {
  releases.splice(0).forEach((release) => release())
  resetFakeThreadBackend()
})

describe("a live thread's UI-only parts", () => {
  it("never shows them alone while the first load still reads the items", async () => {
    addStartedThread(THREAD_ID)
    const answerItems = holdAnswers("GET /items")
    const layouts: string[][] = []
    releases.push(liveThread(THREAD_ID).store.subscribe(() => layouts.push(liveLayout())))
    releases.push(liveThread(THREAD_ID).attach())
    socket()
    await new Promise((resolve) => setTimeout(resolve, 20))
    answerItems()

    await vi.waitFor(() => expect(liveLayout()).toEqual(["u1", "c1", "part:started"]))
    expect(layouts).not.toContainEqual(["part:started"])
  })

  it("counts them as loaded only once their read has answered", async () => {
    addStartedThread("unopened")
    const answerUiParts = holdAnswers("GET /ui-parts")
    // A thread the page never held: one held before has been emptied, which also forgets its parts
    const { store, attach } = liveThread("unopened")
    releases.push(attach())
    socket()
    await vi.waitFor(() => expect(store.get().isLoaded).toBe(true))
    expect(store.get().hasLoadedUiParts).toBe(false)

    answerUiParts()

    await vi.waitFor(() => expect(store.get().hasLoadedUiParts).toBe(true))
    expect(layout(store.get().thread.transcript.items)).toEqual(["u1", "c1", "part:started"])
  })

  it("does not count those of an earlier opening as loaded once the thread was emptied", async () => {
    addStartedThread(THREAD_ID)
    const { store, attach } = liveThread(THREAD_ID)
    const release = attach()
    socket()
    await vi.waitFor(() => expect(store.get().hasLoadedUiParts).toBe(true))
    release()
    dropRestingThreads()

    const answerUiParts = holdAnswers("GET /ui-parts")
    releases.push(attach())
    socket()
    await vi.waitFor(() => expect(store.get().isLoaded).toBe(true))
    expect(store.get().hasLoadedUiParts).toBe(false)
    answerUiParts()
    await vi.waitFor(() => expect(store.get().hasLoadedUiParts).toBe(true))
  })

  it("reads them with the items and again on ui_parts_changed", async () => {
    const thread = addStartedThread(THREAD_ID)
    releases.push(liveThread(THREAD_ID).attach())
    socket()
    await vi.waitFor(() => expect(liveLayout()).toEqual(["u1", "c1", "part:started"]))

    thread.uiParts = [part("started", 3), part("exited", 4)]
    socket().frame({ type: "ui_parts_changed", threadId: THREAD_ID })

    await vi.waitFor(() => expect(liveLayout()).toEqual(["u1", "c1", "part:started", "part:exited"]))
  })
})
