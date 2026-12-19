// Engine items and events mapped onto ThreadItems as contract thread-view states.
import { describe, expect, it } from "vitest"
import type { EngineEvent, TranscriptItem } from "@/lib/domain/threads"
import { applyThreadEvents, emptyThreadState, loadThreadState } from "../transcript"

const THREAD = "t1"
const base = { turn: "turn-1", at: "2026-01-01T00:00:00Z" }
let cursor = 0

function itemEvent(type: "item.added" | "item.updated", item: TranscriptItem): EngineEvent {
  cursor += 1
  return { type, item, cursor: `c${cursor}`, session: THREAD, at: base.at }
}

function turnEvent(type: "turn.started"): EngineEvent {
  return { type, turn: "turn-1", cursor: "c-turn", session: THREAD, at: base.at }
}

describe("mapping engine items", () => {
  it("merges a tool call and its result by callId into one item keyed by the call", () => {
    const state = loadThreadState(THREAD, [
      { ...base, id: "call-item", type: "tool_call", callId: "k1", name: "bash", input: { command: "ls" } },
      { ...base, id: "a1", type: "assistant", text: "running" },
      { ...base, id: "result-item", type: "tool_result", callId: "k1", output: "file.txt", isError: false, images: [{ id: "img1", mimeType: "image/png" }] },
    ], "idle")

    expect(state.transcript.items).toHaveLength(2)
    expect(state.transcript.items[0]).toMatchObject({
      kind: "toolCall", itemId: "call-item", callId: "k1", toolName: "bash", args: { command: "ls" },
      result: { content: "file.txt", isError: false, images: [{ url: expect.stringMatching(/\/threads\/t1\/images\/img1\?mime=image%2Fpng$/), mimeType: "image/png" }] },
    })
  })

  it("leaves a tool call without result until the result arrives", () => {
    const state = loadThreadState(THREAD, [{ ...base, id: "c", type: "tool_call", callId: "k", name: "read", input: null }], "idle")
    expect(state.transcript.items[0]).not.toHaveProperty("result")
  })

  it.each([
    ["pi.custom/factory-state", "custom/factory-state"],
    ["pi.entry/btw", "entry/btw"],
    ["pi.widget/inspect", "widget/inspect"],
  ])("turns the %s tool into a pi harness item with input and parsed output merged", (toolName, type) => {
    const state = loadThreadState(THREAD, [
      { ...base, id: "x", type: "tool_call", callId: "k", name: toolName, input: { placement: "above" } },
      { ...base, id: "y", type: "tool_result", callId: "k", output: JSON.stringify({ content: "hi", details: { n: 1 } }), isError: false },
    ], "idle")

    expect(state.transcript.items).toEqual([
      { kind: "harness", itemId: "x", harness: "pi", type, payload: { placement: "above", content: "hi", details: { n: 1 } } },
    ])
  })

  it("passes native items through as harness items", () => {
    const state = loadThreadState(THREAD, [{ ...base, id: "n", type: "native", harness: "claudeCode", kind: "compaction", data: { tokens: 3 } }], "idle")
    expect(state.transcript.items).toEqual([{ kind: "harness", itemId: "n", harness: "claudeCode", type: "compaction", payload: { tokens: 3 } }])
  })

  it("strips context references from user text and keeps their labels", () => {
    const state = loadThreadState(THREAD, [{
      ...base, id: "u", type: "user",
      content: [{ type: "text", text: "Fix this [main.py](t3-context://v1/file/abc) please" }, { type: "image", image: { id: "i", mimeType: "image/jpeg" } }],
    }], "idle")

    expect(state.transcript.items[0]).toMatchObject({ kind: "user", text: "Fix this  please", contextLabels: ["main.py"], images: [{ mimeType: "image/jpeg" }] })
  })
})

describe("applying events", () => {
  it("replaces items by id on item.updated and on a re-delivered item.added", () => {
    const loaded = loadThreadState(THREAD, [{ ...base, id: "u", type: "user", content: [{ type: "text", text: "hi" }] }], "idle")
    const state = applyThreadEvents(loaded, THREAD, [
      itemEvent("item.added", { ...base, id: "a", type: "assistant", text: "He" }),
      itemEvent("item.updated", { ...base, id: "a", type: "assistant", text: "Hello" }),
      itemEvent("item.added", { ...base, id: "u", type: "user", content: [{ type: "text", text: "hi" }] }),
      itemEvent("item.added", { ...base, id: "a", type: "assistant", text: "Hello" }),
    ])

    expect(state.transcript.items.map((item) => item.itemId)).toEqual(["u", "a"])
    expect(state.transcript.items[1]).toMatchObject({ text: "Hello" })
  })

  it("updates the merged tool item when its result arrives as an event", () => {
    const state = applyThreadEvents(emptyThreadState(), THREAD, [
      itemEvent("item.added", { ...base, id: "c", type: "tool_call", callId: "k", name: "bash", input: {} }),
      itemEvent("item.added", { ...base, id: "r", type: "tool_result", callId: "k", output: "done", isError: true }),
      itemEvent("item.updated", { ...base, id: "r", type: "tool_result", callId: "k", output: "done", isError: true }),
    ])

    expect(state.transcript.items).toHaveLength(1)
    expect(state.transcript.items[0]).toMatchObject({ itemId: "c", result: { content: "done", isError: true } })
  })

  it("holds the running turn's reply as streaming until another item follows", () => {
    const streaming = applyThreadEvents(emptyThreadState(), THREAD, [
      turnEvent("turn.started"),
      itemEvent("item.added", { ...base, id: "a", type: "assistant", text: "Hel" }),
      itemEvent("item.updated", { ...base, id: "a", type: "assistant", text: "Hello" }),
    ])
    expect(streaming.transcript).toMatchObject({ items: [], streaming: { itemId: "a", text: "Hello" }, status: "running" })

    const followed = applyThreadEvents(streaming, THREAD, [
      itemEvent("item.added", { ...base, id: "c", type: "tool_call", callId: "k", name: "bash", input: {} }),
    ])
    expect(followed.transcript.items.map((item) => item.itemId)).toEqual(["a", "c"])
    expect(followed.transcript.streaming).toBeNull()
  })
})
