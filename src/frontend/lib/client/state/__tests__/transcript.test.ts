// Engine items and events mapped onto ThreadItems.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import type { EngineEvent, Json, TranscriptItem, UiPart } from "@/lib/domain/threads"
import type { ThreadItem, ThreadState } from "../threadTypes"
import { applyThreadEvents, emptyThreadState, loadThreadState, withLiveProgress, withUiParts } from "../transcript"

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

  it("keeps the patch of a result that changed a file", () => {
    const state = loadThreadState(THREAD, [
      { ...base, id: "c", type: "tool_call", callId: "k", name: "edit", input: { path: "a.txt" } },
      { ...base, id: "r", type: "tool_result", callId: "k", output: "Replaced", isError: false, images: [], diff: "@@ -1 +1 @@" },
    ], "idle")
    expect(state.transcript.items[0]).toMatchObject({ result: { content: "Replaced", diff: "@@ -1 +1 @@" } })
  })

  it("keeps the card of a result, live and after a read, and leaves it out when the tool gave none", () => {
    const card = { title: "wave merged" }
    const call: TranscriptItem = { ...base, id: "c", type: "tool_call", callId: "k", name: "factory", input: {} }
    const result: TranscriptItem = { ...base, id: "r", type: "tool_result", callId: "k", output: "ok", isError: false }
    const read = loadThreadState(THREAD, [call, { ...result, card }], "idle")
    const live = applyThreadEvents(loadThreadState(THREAD, [call], "running"), THREAD, [itemEvent("item.added", { ...result, card })])
    const cardless = loadThreadState(THREAD, [call, result], "idle")

    expect(read.transcript.items[0]).toMatchObject({ result: { card } })
    expect(live.transcript.items[0]).toMatchObject({ result: { card } })
    expect(cardless.transcript.items[0]).not.toHaveProperty("result.card")
  })

  it("keeps how long the tool ran, and leaves it out when the engine names none", () => {
    const [timed, untimed] = [{ durationMs: 8400 }, {}].map((duration) => loadThreadState(THREAD, [
      { ...base, id: "c", type: "tool_call", callId: "k", name: "bash", input: {} },
      { ...base, id: "r", type: "tool_result", callId: "k", output: "ok", isError: false, images: [], ...duration },
    ], "idle").transcript.items[0])
    expect(timed).toMatchObject({ result: { content: "ok", durationMs: 8400 } })
    expect(untimed).not.toHaveProperty("result.durationMs")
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
      { kind: "harness", itemId: "x", turnId: "turn-1", harness: "pi", type, payload: { placement: "above", content: "hi", details: { n: 1 } } },
    ])
  })

  it("passes native items through as harness items", () => {
    const state = loadThreadState(THREAD, [{ ...base, id: "n", type: "native", harness: "claudeCode", kind: "compaction", data: { tokens: 3 } }], "idle")
    expect(state.transcript.items).toEqual([{ kind: "harness", itemId: "n", turnId: "turn-1", harness: "claudeCode", type: "compaction", payload: { tokens: 3 } }])
  })

  it("shows a harness's error item as its message, and the failed turn adds no generic line", () => {
    const message = "Mistral API error (402): plan's monthly included API usage is used up"
    const loaded = loadThreadState(THREAD, [
      { ...base, id: "e", type: "native", harness: "pi-bare", kind: "error", data: { title: "Provider error", message } },
    ], "running")
    const failed: EngineEvent = {
      type: "turn.ended", turn: "turn-1", result: { status: "failed", reason: "error", message: "Turn run:1 failed" },
      cursor: "c-end", session: THREAD, at: base.at,
    } as EngineEvent

    const state = applyThreadEvents(loaded, THREAD, [failed])

    expect(state.transcript.items).toEqual([{ kind: "notice", itemId: "e", turnId: "turn-1", level: "error", text: message }])
  })

  it("reads the message of a provider failure the engine stores under failure", () => {
    const message = "400: Provider returned error"
    const state = loadThreadState(THREAD, [
      { ...base, id: "e", type: "native", harness: "pi-bare", kind: "error", data: { title: "Provider error", failure: { class: "provider_error", message } } },
    ], "idle")

    expect(state.transcript.items).toEqual([{ kind: "notice", itemId: "e", turnId: "turn-1", level: "error", text: message }])
  })

  it("strips context references from user text and keeps their labels", () => {
    const state = loadThreadState(THREAD, [{
      ...base, id: "u", type: "user",
      content: [{ type: "text", text: "Fix this [main.py](t3-context://v1/file/abc) please" }, { type: "image", image: { id: "i", mimeType: "image/jpeg" } }],
    }], "idle")

    expect(state.transcript.items[0]).toMatchObject({ kind: "user", text: "Fix this  please", contextLabels: ["main.py"], images: [{ mimeType: "image/jpeg" }] })
  })

  const notice = "<agent-notice>A merge follows, call `hold_merge` to stop it.</agent-notice>"
  it.each([
    ["one message", `one\n\n${notice}`, "one"],
    ["several notices", `one\n\n${notice}\n\n${notice}`, "one"],
    ["messages the engine joined", `one\n\n${notice}\n\ntwo\n\n${notice}`, "one\n\ntwo"],
  ])("leaves out of a user's message what was added for the agent alone: %s", (_case, text, shown) => {
    const state = loadThreadState(THREAD, [{ ...base, id: "u", type: "user", content: [{ type: "text", text }] }], "idle")

    expect(state.transcript.items[0]).toMatchObject({ kind: "user", text: shown })
  })
})

describe("live progress", () => {
  const call: TranscriptItem = { ...base, id: "c", type: "tool_call", callId: "k", name: "bash", input: { command: "make" } }
  const result: TranscriptItem = { ...base, id: "r", type: "tool_result", callId: "k", output: "all", isError: true }
  const event = (body: object) => ({ cursor: "c", session: THREAD, at: base.at, ...body }) as EngineEvent
  const activity = { kind: "tools" as const, callIds: ["k"], startedAt: { k: base.at }, since: base.at }
  const running = applyThreadEvents(emptyThreadState("running"), THREAD, [
    itemEvent("item.added", call), event({ type: "activity", activity }), event({ type: "tool.output", callId: "k", output: "half" }),
  ])

  it("shows a running call's output until its result, and the activity until the turn ends", () => {
    expect(running.activity).toEqual(activity)
    expect(running.transcript.items).toMatchObject([{ callId: "k", liveOutput: "half", startedAt: base.at }])

    const ended = applyThreadEvents(running, THREAD, [
      itemEvent("item.added", result), event({ type: "turn.ended", turn: "turn-1", result: { status: "completed", usage: null } }),
    ])
    expect(ended.activity).toBeNull()
    expect(ended.transcript.items[0]).toMatchObject({ itemId: "c", result: { content: "all", isError: true } })
    expect(ended.transcript.items[0]).not.toHaveProperty("liveOutput")
    expect(ended.transcript.items[0]).not.toHaveProperty("startedAt")
  })

  it("times only the calls still running: an ended one waits for its siblings' results without a time", () => {
    const sibling: TranscriptItem = { ...call, id: "c2", callId: "k2" }
    const both = applyThreadEvents(running, THREAD, [
      itemEvent("item.added", sibling), event({ type: "activity", activity: { ...activity, callIds: ["k", "k2"], startedAt: { k: base.at, k2: base.at } } }),
    ])
    expect(both.transcript.items).toMatchObject([{ callId: "k", startedAt: base.at }, { callId: "k2", startedAt: base.at }])

    const oneEnded = applyThreadEvents(both, THREAD, [event({ type: "activity", activity: { ...activity, callIds: ["k2"], startedAt: { k2: base.at } } })])
    expect(oneEnded.transcript.items[0]).not.toHaveProperty("startedAt")
    expect(oneEnded.transcript.items[1]).toMatchObject({ startedAt: base.at })

    const allEnded = applyThreadEvents(oneEnded, THREAD, [event({ type: "activity", activity: { kind: "waiting", since: base.at } })])
    expect(allEnded.transcript.items[1]).not.toHaveProperty("startedAt")
  })

  it("survives a reload while the thread runs, not one that finds it idle", () => {
    const reread = (status: "running" | "idle") => withLiveProgress(loadThreadState(THREAD, [call], status), THREAD, running)

    expect(reread("running")).toMatchObject({ activity, transcript: { items: [{ liveOutput: "half", startedAt: base.at }] } })
    expect(reread("idle").activity).toBeNull()
  })
})

describe("an answer still being written", () => {
  const prompt: TranscriptItem = { ...base, id: "u", type: "user", content: [{ type: "text", text: "go" }] }
  const answer = (text: string): TranscriptItem => ({ ...base, id: "a", type: "assistant", text })
  const appended = (offset: number, text: string, itemId = "a"): EngineEvent =>
    ({ type: "item.appended", itemId, offset, text, cursor: "c", session: THREAD, at: base.at })
  const writing = applyThreadEvents(loadThreadState(THREAD, [prompt], "running"), THREAD, [itemEvent("item.added", answer("Hello"))])

  it("grows by appended text, once for an event applied twice", () => {
    const more = appended(5, " world")

    const grown = applyThreadEvents(writing, THREAD, [more])
    const again = applyThreadEvents(grown, THREAD, [more])

    expect(again.transcript.streaming).toMatchObject({ itemId: "a", text: "Hello world" })
    expect(again.transcript.streaming).toBe(grown.transcript.streaming)
  })

  it.each([
    ["beyond the known text", appended(9, "lost")],
    ["for an unknown item", appended(0, "lost", "unknown")],
  ])("ignores text %s until the next whole item repairs it", (_case, event) => {
    const ignored = applyThreadEvents(writing, THREAD, [event])
    const repaired = applyThreadEvents(ignored, THREAD, [itemEvent("item.updated", answer("Hello world, whole"))])

    expect(ignored.transcript).toEqual(writing.transcript)
    expect(repaired.transcript.streaming).toMatchObject({ text: "Hello world, whole" })
  })

  it("stays through a read that lacks it and keeps growing", () => {
    const reread = withLiveProgress(loadThreadState(THREAD, [prompt], "running"), THREAD, writing)

    const grown = applyThreadEvents(reread, THREAD, [appended(5, " again")])

    expect(grown.transcript.items).toMatchObject([{ itemId: "u" }])
    expect(grown.transcript.streaming).toMatchObject({ itemId: "a", turnId: "turn-1", text: "Hello again" })
  })

  it("stays behind its reasoning through a read that lacks both", () => {
    const reasoning: TranscriptItem = { ...base, id: "r", type: "reasoning", text: "Think" }
    const reasoned = applyThreadEvents(loadThreadState(THREAD, [prompt], "running"), THREAD, [
      itemEvent("item.added", reasoning), itemEvent("item.added", answer("Hello")),
    ])

    const reread = withLiveProgress(loadThreadState(THREAD, [prompt], "running"), THREAD, reasoned)
    const completed = applyThreadEvents(reread, THREAD, [itemEvent("item.updated", reasoning), itemEvent("item.updated", answer("Hello"))])

    expect([...completed.transcript.items, completed.transcript.streaming]).toMatchObject([{ itemId: "u" }, { itemId: "r" }, { itemId: "a" }])
  })

  it("is shown once, as read, after a read that holds it", () => {
    const reread = withLiveProgress(loadThreadState(THREAD, [prompt, answer("Hello, finished")], "running"), THREAD, writing)

    const shown = [...reread.transcript.items, reread.transcript.streaming].filter((item) => item?.itemId === "a")
    expect(shown).toMatchObject([{ text: "Hello, finished" }])
  })
})

describe("nested calls of a codemode call", () => {
  const SCRIPT = "codemode-1"
  const scriptCall: TranscriptItem = { ...base, id: "turn-1/call:script", type: "tool_call", callId: SCRIPT, name: "codemode", input: { code: "await tools.read({ path: 'a' })" } }
  const scriptResult: TranscriptItem = { ...base, id: "turn-1/result:script", type: "tool_result", callId: SCRIPT, output: "Script completed", isError: false }
  const nestedCall = (index: number, name: string, input: Json): TranscriptItem =>
    ({ ...base, id: `turn-1/call:${SCRIPT}/${index}`, type: "tool_call", callId: `${SCRIPT}/${index}`, name, input, parentCallId: SCRIPT })
  const nestedResult = (index: number, output: string, isError: boolean): TranscriptItem =>
    ({ ...base, id: `turn-1/result:${SCRIPT}/${index}`, type: "tool_result", callId: `${SCRIPT}/${index}`, output, isError, parentCallId: SCRIPT })

  const succeeded = [nestedCall(1, "read", { path: "a" }), nestedResult(1, "", false)]
  const failed = [nestedCall(2, "bash", { command: "false" }), nestedResult(2, "exit code 1", true)]
  const unfinished = [nestedCall(3, "grep", { pattern: "x" })]
  const argumentsDropped = [nestedCall(4, "write", null), nestedResult(4, "", false)]
  const inStartOrder: TranscriptItem[] = [scriptCall, ...succeeded, ...failed, ...unfinished, ...argumentsDropped, scriptResult]

  const expectedItem = {
    kind: "toolCall", itemId: "turn-1/call:script", turnId: "turn-1", callId: SCRIPT, toolName: "codemode", args: { code: "await tools.read({ path: 'a' })" }, calledAt: base.at,
    result: { content: "Script completed", isError: false, images: [] },
    nestedCalls: [
      { callId: `${SCRIPT}/1`, parentCallId: SCRIPT, toolName: "read", args: { path: "a" }, result: { content: "", isError: false } },
      { callId: `${SCRIPT}/2`, parentCallId: SCRIPT, toolName: "bash", args: { command: "false" }, result: { content: "exit code 1", isError: true } },
      { callId: `${SCRIPT}/3`, parentCallId: SCRIPT, toolName: "grep", args: { pattern: "x" } },
      { callId: `${SCRIPT}/4`, parentCallId: SCRIPT, toolName: "write", args: null, result: { content: "", isError: false } },
    ],
  }

  it("maps the script call and its nested calls onto one toolCall item, nested calls in start order", () => {
    const state = loadThreadState(THREAD, inStartOrder, "idle")

    expect(state.transcript.items).toEqual([expectedItem])
  })

  it("gives the same item when the items arrive as events in another order", () => {
    const reordered: TranscriptItem[] = [
      succeeded[1], scriptCall, succeeded[0], failed[0], scriptResult, failed[1], unfinished[0],
      argumentsDropped[1], argumentsDropped[0], succeeded[0], scriptResult,
    ]
    const events = reordered.map((item, index) => itemEvent(index % 2 === 0 ? "item.added" : "item.updated", item))

    const state = applyThreadEvents(emptyThreadState(), THREAD, events)

    expect(state.transcript.items).toEqual([expectedItem])
  })

  it("shows no item for nested calls whose parent call is unknown", () => {
    const state = loadThreadState(THREAD, [...succeeded, ...failed, scriptResult], "idle")

    expect(state.transcript.items).toEqual([])
  })

  it("lists a call a nested call made after it, under the agent's own call", () => {
    const deeper: TranscriptItem = { ...base, id: "turn-1/call:deep", type: "tool_call", callId: `${SCRIPT}/1/1`, name: "ls", input: {}, parentCallId: `${SCRIPT}/1` }
    const state = loadThreadState(THREAD, [scriptCall, ...succeeded, deeper, ...failed], "idle")

    const [item] = state.transcript.items
    expect(item.kind === "toolCall" && item.nestedCalls?.map((call) => call.callId)).toEqual([`${SCRIPT}/1`, `${SCRIPT}/1/1`, `${SCRIPT}/2`])
  })

  it("maps calls without nested calls as before, with no nestedCalls key", () => {
    const state = loadThreadState(THREAD, [
      { ...base, id: "c", type: "tool_call", callId: "k", name: "bash", input: { command: "ls" } },
      { ...base, id: "r", type: "tool_result", callId: "k", output: "a", isError: false },
    ], "idle")

    expect(state.transcript.items).toEqual([
      { kind: "toolCall", itemId: "c", turnId: "turn-1", callId: "k", toolName: "bash", args: { command: "ls" }, calledAt: base.at, result: { content: "a", isError: false, images: [] } },
    ])
  })
})

describe("harness-neutral items", () => {
  it("keeps the title, ledger, nested children and freed tokens of folds and prunes", () => {
    const grandchild = { from: "u1", to: "a0", summary: "Start", freedTokens: 100 }
    const child = { from: "u1", to: "a1", summary: "First", freedTokens: 300, children: [grandchild] }
    const state = loadThreadState(THREAD, [
      {
        ...base, id: "f", type: "context_folded", from: "u1", to: "a3", summary: "All", freedTokens: 900,
        title: "Epoch", ledger: ["Use bun"], children: [child],
      },
      { ...base, id: "p", type: "context_pruned", callIds: ["k1"], summary: "Reads", freedTokens: 50 },
    ], "idle")

    expect(state.transcript.items).toMatchObject([
      {
        kind: "contextFolded", freedTokens: 900, title: "Epoch", ledger: ["Use bun"],
        children: [{ fromItemId: "u1", toItemId: "a1", summary: "First", children: [{ fromItemId: "u1", toItemId: "a0", summary: "Start" }] }],
      },
      { kind: "contextPruned", freedTokens: 50 },
    ])
  })

  it("maps folded and pruned context to their items, each carrying its turn", () => {
    const state = loadThreadState(THREAD, [
      { ...base, id: "f", type: "context_folded", from: "u1", to: "a3", summary: "Explored the repo", freedTokens: 1200 },
      { ...base, turn: "turn-2", id: "p", type: "context_pruned", callIds: ["k1", "k2"], summary: "Old reads", freedTokens: null },
    ], "idle")

    expect(state.transcript.items).toEqual([
      { kind: "contextFolded", itemId: "f", turnId: "turn-1", fromItemId: "u1", toItemId: "a3", summary: "Explored the repo", freedTokens: 1200 },
      { kind: "contextPruned", itemId: "p", turnId: "turn-2", callIds: ["k1", "k2"], summary: "Old reads", freedTokens: null },
    ])
  })

  it("turns status and notice items into no ThreadItem", () => {
    const harness = { kind: "harness" as const }
    const state = loadThreadState(THREAD, [
      { ...base, id: "s", type: "status", origin: harness, key: "agent-proc", text: "1 running" },
      { ...base, id: "n", type: "notice", origin: harness, level: "warning", text: "Careful" },
      { ...base, id: "a", type: "assistant", text: "ok" },
    ], "idle")

    expect(state.transcript.items.map((item) => item.itemId)).toEqual(["a"])
  })

  it("drops an item type it does not know and loads the rest", () => {
    const unknown = { ...base, id: "x", type: "from_a_newer_bridge", data: 1 } as unknown as TranscriptItem
    const state = loadThreadState(THREAD, [unknown, { ...base, id: "a", type: "assistant", text: "ok" }], "idle")
    const added = applyThreadEvents(state, THREAD, [itemEvent("item.added", { ...unknown, id: "y" })])

    expect(added.transcript.items.map((item) => item.itemId)).toEqual(["a"])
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

  it("replaces a re-delivered item behind an imported history", () => {
    const history: ThreadItem[] = [{ kind: "assistant", itemId: "history:1", text: "old" }]
    const settled: TranscriptItem = { ...base, id: "a1", type: "assistant", text: "first" }
    const loaded = loadThreadState(THREAD, [settled, { ...base, id: "a2", type: "assistant", text: "second" }], "idle", history)

    const state = applyThreadEvents(loaded, THREAD, [itemEvent("item.added", { ...settled, text: "first again" })])

    expect(state.transcript.items).toMatchObject([{ text: "old" }, { text: "first again" }, { text: "second" }])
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

describe("identity of the items", () => {
  const event = (rest: object) => ({ ...rest, cursor: "c-identity", session: THREAD, at: base.at }) as EngineEvent
  const prompt = (text: string): TranscriptItem => ({ ...base, id: "u1", type: "user", content: [{ type: "text", text }] })
  const answer = (text: string): TranscriptItem => ({ ...base, turn: "turn-2", id: "a2", type: "assistant", text })
  const exit: UiPart = {
    callId: "exit", tool: "terminal", at: base.at, content: { type: "processExit", process: "build", exit: "0", output: "ok" },
  }

  /** Two settled items, the second paired with its process's exit, and a streaming answer. */
  function streamingState(): ThreadState {
    const loaded = loadThreadState(THREAD, [
      prompt("go"),
      {
        ...base, turn: "turn-2", id: "i2", type: "context_injected", text: "build exited 0.", summary: "build exited 0", outcome: "success",
        source: { kind: "process", name: "build" }, react: true,
      },
      answer("He"),
    ], "running")
    return withUiParts(loaded, THREAD, [exit])
  }

  it.each<{ change: string; events: EngineEvent[] }>([
    { change: "an update of the streaming item", events: [itemEvent("item.updated", answer("Hello"))] },
    { change: "context usage", events: [event({ type: "context.usage", usage: { usedTokens: 1, maxTokens: 2 } })] },
    { change: "the session status", events: [event({ type: "session.updated", summary: { status: "running" } })] },
    { change: "pending messages", events: [event({ type: "pending.updated", pending: [] })] },
    { change: "a started turn", events: [turnEvent("turn.started")] },
  ])("keeps the items array on $change", ({ events }) => {
    const previous = streamingState()
    expect(previous.transcript.items[1]).toMatchObject({ processExit: { output: "ok" } })

    expect(applyThreadEvents(previous, THREAD, events).transcript.items).toBe(previous.transcript.items)
  })

  it.each<{ change: string; apply: (state: ThreadState) => ThreadState; changedIndex: number }>([
    {
      change: "an update of a settled item",
      apply: (state) => applyThreadEvents(state, THREAD, [itemEvent("item.updated", prompt("go on"))]),
      changedIndex: 0,
    },
    { change: "an exit no longer paired", apply: (state) => withUiParts(state, THREAD, []), changedIndex: 1 },
  ])("answers a new array with only the changed item new on $change", ({ apply, changedIndex }) => {
    const state = streamingState()
    const previousItems = state.transcript.items

    const nextItems = apply(state).transcript.items

    expect(nextItems).not.toBe(previousItems)
    expect(nextItems.map((item, index) => item === previousItems[index])).toEqual(previousItems.map((_, index) => index !== changedIndex))
  })
})

describe("ended background processes", () => {
  const second = (value: number) => `2026-01-01T00:00:0${value}Z`

  const injected = (id: string, process: string, at: number): TranscriptItem => ({
    ...base, at: second(at), id, type: "context_injected", text: `Background process ${process} exited 0.`, summary: `${process} exited 0`,
    outcome: "success", source: { kind: "process", name: process }, react: true,
  })

  const exitPart = (process: string, output: string, at: number): UiPart =>
    ({ callId: `terminal-${output}`, tool: "terminal", at: second(at), content: { type: "processExit", process, exit: "0", output } })

  /** A transcript built by delivering each step in order: items as `item.added` events, parts as a `ui-parts` read. */
  type Step = { items: TranscriptItem[] } | { parts: UiPart[] }

  function deliver(steps: Step[]): ThreadState {
    return steps.reduce((state, step) => "parts" in step
      ? withUiParts(state, THREAD, step.parts)
      : applyThreadEvents(state, THREAD, step.items.map((item) => itemEvent("item.added", item))), emptyThreadState())
  }

  /** Each item as its id, an injected context with its paired output (null: none), a UI-only part as `part`. */
  function rows(state: ThreadState): (string | null)[][] {
    return state.transcript.items.map((item) => {
      if (item.kind === "contextInjected") return [item.itemId, item.processExit?.output ?? null]
      return [item.kind === "uiPart" ? "part" : item.itemId]
    })
  }

  it.each<{ case: string; steps: Step[]; expected: (string | null)[][] }>([
    {
      case: "two runs of one process each get the part of their own time",
      steps: [
        { items: [injected("i1", "agent-build", 2), injected("i2", "agent-build", 5)] },
        { parts: [exitPart("agent-build", "first", 1), exitPart("agent-build", "second", 4)] },
      ],
      expected: [["i1", "first"], ["i2", "second"]],
    },
    {
      case: "an item without a part keeps its row without output",
      steps: [{ items: [injected("i1", "agent-build", 2)] }, { parts: [exitPart("agent-other", "other", 1), exitPart("agent-build", "later", 3)] }],
      expected: [["i1", null]],
    },
    {
      case: "a part without an item shows nothing",
      steps: [{ items: [{ ...base, id: "a", type: "assistant", text: "ok" }] }, { parts: [exitPart("agent-build", "lonely", 1)] }],
      expected: [["a"]],
    },
    {
      case: "a part arriving after its item attaches to it",
      steps: [{ parts: [] }, { items: [injected("i1", "agent-build", 2)] }, { parts: [exitPart("agent-build", "done", 1)] }],
      expected: [["i1", "done"]],
    },
    {
      case: "an item arriving after its part takes it",
      steps: [{ parts: [exitPart("agent-build", "done", 1)] }, { items: [injected("i1", "agent-build", 2)] }],
      expected: [["i1", "done"]],
    },
    {
      case: "other terminal parts without a tool call stay dropped",
      steps: [
        { items: [{ ...base, id: "a", type: "assistant", text: "ok" }] },
        { parts: [{ callId: "old", tool: "terminal", at: second(1), content: "agent-build exited 2" }] },
      ],
      expected: [["a"]],
    },
  ])("pairs exit parts: $case", ({ steps, expected }) => {
    expect(rows(deliver(steps))).toEqual(expected)
  })

  it("maps an injection of another source to a row with its summary and text", () => {
    const state = loadThreadState(THREAD, [{
      ...base, id: "i", type: "context_injected", text: "Index rebuilt.", summary: "Index rebuilt", outcome: "info",
      source: { kind: "toolServer", server: "gigachad" }, react: false,
    }], "idle")

    expect(state.transcript.items).toEqual([{
      kind: "contextInjected", itemId: "i", turnId: "turn-1", text: "Index rebuilt.", summary: "Index rebuilt", outcome: "info",
      source: { kind: "toolServer", server: "gigachad" },
    }])
  })

  const MERGED = "The commits a1..b2 of your source branch were merged into your branch; they change files your work touches or imports."
  const CHANGED = "Changed files that matter to your work:\n- a.ts\n- b.ts\n\nCommits on them:\n- fix: c\n\nDiff:\n- d"
  const CONFLICT = "`master` moved, and this worktree conflicts with it in `a.ts`. Resolve this first."
  const MERGED_TITLE = "New changes were merged into this work: 2 related files"
  const CONFLICT_TITLE = "New changes conflict with this work, the agent resolves them"

  it.each([
    ["a merge", `${MERGED}\n\n${CHANGED}`, MERGED_TITLE],
    ["a diff that speaks of conflicts", `${MERGED}\n\n${CHANGED}\n${CONFLICT}\nConflicts: these files`, MERGED_TITLE],
    ["the worktree's conflict", `${CONFLICT}\n\n${MERGED}\n\n${CHANGED}`, CONFLICT_TITLE],
    ["a task's conflict", `${MERGED}\n\nConflicts: these files hold conflict markers.\n- a.ts`, CONFLICT_TITLE],
  ])("shows the factory's branch sync message as one row that names %s", (_, content, summary) => {
    const state = loadThreadState(THREAD, [{
      ...base, id: "s", type: "native", harness: "pi", kind: "custom/factory-sync", data: { content, display: true },
    }], "idle")

    expect(state.transcript.items).toMatchObject([{ kind: "contextInjected", itemId: "s", text: content, summary }])
  })
})

describe("extension dialogs", () => {
  const request = { requestId: "d1", session: THREAD, title: "Pick", message: null, timeoutMs: null, kind: "select" as const, options: ["a", "b"] }
  const event = (rest: { type: "dialog.requested"; request: typeof request } | { type: "dialog.ended"; requestId: string; outcome: "answered" }): EngineEvent =>
    ({ ...rest, cursor: "c-dialog", session: THREAD, at: base.at })

  it("opens a dialog as waiting and clears it when it ends", () => {
    const open = applyThreadEvents(emptyThreadState("running"), THREAD, [event({ type: "dialog.requested", request })])
    expect(open.transcript).toMatchObject({ status: "waiting", dialog: { type: "extension", request: { requestId: "d1" } } })

    const ended = applyThreadEvents(open, THREAD, [event({ type: "dialog.ended", requestId: "d1", outcome: "answered" })])
    expect(ended.transcript).toMatchObject({ status: "running", dialog: null })
  })
})
