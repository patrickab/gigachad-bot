// The phone's thread session at 390x844 against a fake backend (thread routes faked at fetch, the thread socket faked
// as lib/client's stream tests do): the transcript lists tool calls as one line that opens on tap, the composer sends a
// prompt when idle, steers or queues a follow-up while running, interrupts, and the picker changes the model. Text typed
// while a send is pending stays, behind the sent text if the send fails. Across a
// dropped socket it shows the thread reconnecting, then every event once, though the backend delivers the last one again.
// The last case records the opening and a send for the performance records.
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { dropRestingThreads } from "@/lib/client"
import { startPageRecording } from "@/lib/perf"
import { takeRecords } from "@/lib/perf/records"
import type { EngineEvent, Harness, ThreadSummary, TranscriptItem } from "@/lib/domain/threads"
import { useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import { ThreadConversation } from "../thread/ThreadConversation"
import { startSessionOpening } from "../ui"

/** An engine event without the fields the fake socket fills in. */
type EventBody = EngineEvent extends infer Event ? (Event extends unknown ? Omit<Event, "cursor" | "session" | "at"> : never) : never

const RECONNECT_WAIT_MS = 5_000
const PHONE_WIDTH_PX = 390
const PHONE_HEIGHT_PX = 844
const at = "2026-01-01T00:00:00Z"
let cursor = 0

class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = 0
  subscribes: { threadId: string; cursor?: string }[] = []
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: ((event: { reason: string }) => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    const { type, threadId, cursor } = JSON.parse(data) as { type: string; threadId: string; cursor?: string }
    if (type !== "subscribe") return
    this.subscribes.push({ threadId, cursor })
    const answer = { type: "subscribed", threadId, resumed: cursor !== undefined }
    act(() => this.onmessage?.({ data: JSON.stringify(answer) }))
  }

  close() {}

  open() {
    this.readyState = FakeSocket.OPEN
    act(() => this.onopen?.())
  }

  emit(threadId: string, event: EventBody) {
    this.deliver([engineEvent(threadId, event)])
  }

  deliver(events: EngineEvent[]) {
    act(() => events.forEach((event) => this.onmessage?.({ data: JSON.stringify({ type: "event", threadId: event.session, event }) })))
  }

  /** The connection breaks under the client. */
  drop() {
    this.readyState = 3
    act(() => this.onclose?.({ reason: "" }))
  }
}

function engineEvent(threadId: string, event: EventBody): EngineEvent {
  cursor += 1
  return { ...event, cursor: `c${cursor}`, session: threadId, at }
}

const harness: Harness = {
  id: "pi-bare", label: "Pi", available: true, capabilities: [],
  models: [
    { id: "anthropic/opus", label: "Opus", thinkingLevels: ["low", "medium", "high"], contextWindow: null },
    { id: "openai/gpt", label: "GPT", thinkingLevels: [], contextWindow: null },
  ],
}

function summary(threadId: string): ThreadSummary {
  return {
    threadId, title: "Phone thread", cwd: "/w", harness: "pi-bare", model: { harness: "pi-bare", model: "anthropic/opus", thinking: "high" },
    role: null, createdAt: at, updatedAt: at, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
  }
}

const transcript: TranscriptItem[] = [
  { id: "u1", turn: "t1", at, type: "user", content: [{ type: "text", text: "List the folder" }] },
  { id: "call-1", turn: "t1", at, type: "tool_call", callId: "call-1", name: "bash", input: { command: "ls -la" } },
  { id: "result-1", turn: "t1", at, type: "tool_result", callId: "call-1", output: "README.md", isError: false },
  { id: "a1", turn: "t1", at, type: "assistant", text: "The folder holds a readme." },
]

/** How the fake backend answers a take-back. */
let answerTakeBack: () => Response

/** How the fake backend answers a send. */
let answerSend: () => Response | Promise<Response>

/** The writes the fake backend received, as `<method> <route> <body>`. */
const writes: { method: string; route: string; body: unknown }[] = []

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const request = input instanceof Request ? input : new Request(String(input), init)
  const path = new URL(request.url).pathname
  if (path.endsWith("/threads/harnesses")) return jsonResponse([harness])
  const takeBack = path.match(/\/threads\/[^/]+(\/pending\/[^/]+\/take-back)$/)
  if (takeBack) {
    writes.push({ method: request.method, route: takeBack[1], body: null })
    return answerTakeBack()
  }
  const [, threadId, route = ""] = path.match(/\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  if (!threadId) throw new Error(`Unexpected request ${path}`)
  if (request.method !== "GET") {
    writes.push({ method: request.method, route, body: JSON.parse((await request.text()) || "null") })
    if (route === "/send") return answerSend()
    return new Response(null, { status: 204 })
  }
  switch (route) {
    case "": return jsonResponse(summary(threadId))
    case "/items": return jsonResponse({ items: transcript })
    case "/checkpoints": return jsonResponse([])
    case "/ui-parts": return jsonResponse({ parts: [] })
    case "/pending": return jsonResponse([])
    case "/tool-status": return jsonResponse({ lines: [] })
    case "/secrets": return jsonResponse({ requests: [] })
  }
  throw new Error(`Unexpected request ${path}`)
}

function socket(): FakeSocket {
  const current = FakeSocket.instances.at(-1)!
  if (current.readyState !== FakeSocket.OPEN) current.open()
  return current
}

async function openThread(threadId: string) {
  render(<ThreadConversation threadId={threadId} />)
  socket()
  await screen.findByText("The folder holds a readme.")
}

function typeAndSend(text: string) {
  fireEvent.change(screen.getByRole("textbox", { name: "Message" }), { target: { value: text } })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
}

function sends() {
  return writes.filter((write) => write.route === "/send").map((write) => write.body as { text: string; mode: string })
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
  Object.defineProperty(window, "innerWidth", { configurable: true, value: PHONE_WIDTH_PX })
  Object.defineProperty(window, "innerHeight", { configurable: true, value: PHONE_HEIGHT_PX })
  window.dispatchEvent(new Event("resize"))
})

beforeEach(() => {
  dropRestingThreads()
  answerTakeBack = () => jsonResponse({ text: "Afterwards, commit", images: [] })
  answerSend = () => new Response(null, { status: 204 })
})

afterEach(() => {
  writes.length = 0
})

describe("the phone's thread session", () => {
  it("lists the transcript with each tool call one line that opens its input and output on tap", async () => {
    await openThread("listing")
    const list = screen.getByRole("list", { name: "Transcript" })
    expect(within(list).getByText("List the folder")).toBeInTheDocument()
    const toolRow = within(list).getByRole("button", { name: /bash/ })
    expect(toolRow).toHaveAttribute("aria-expanded", "false")
    expect(toolRow).toHaveTextContent("ls -la")
    expect(within(list).queryByText("README.md")).toBeNull()

    fireEvent.click(toolRow)

    expect(within(list).getByRole("region", { name: "Input" })).toHaveTextContent('"command": "ls -la"')
    expect(within(list).getByRole("region", { name: "Output" })).toHaveTextContent("README.md")
  })

  it("sends a prompt while idle and steers into a running turn", async () => {
    await openThread("steering")
    typeAndSend("Count the files")
    await waitFor(() => expect(sends()).toEqual([{ text: "Count the files", images: [], mode: "prompt" }]))

    socket().emit("steering", { type: "turn.started", turn: "t2" })
    expect(await screen.findByRole("radio", { name: "Steer" })).toHaveAttribute("aria-checked", "true")
    typeAndSend("Only markdown files")

    await waitFor(() => expect(sends().at(-1)).toEqual({ text: "Only markdown files", images: [], mode: "steer" }))
    expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("")
  })

  it.each([
    { choice: "Steer", mode: "steer" },
    { choice: "Follow up", mode: "followUp" },
  ])("offers Stop while a dialog is open and sends a message as $mode", async ({ choice, mode }) => {
    const threadId = `dialog-${mode}`
    await openThread(threadId)
    socket().emit(threadId, { type: "turn.started", turn: "t2" })
    socket().emit(threadId, {
      type: "dialog.requested",
      request: { requestId: "d1", session: threadId, title: "Delete the folder?", message: null, timeoutMs: null, kind: "confirm" },
    })

    expect(await screen.findByRole("button", { name: "Stop" })).toBeInTheDocument()
    fireEvent.click(screen.getByRole("radio", { name: choice }))
    typeAndSend("Keep the readme")

    await waitFor(() => expect(sends()).toEqual([{ text: "Keep the readme", images: [], mode }]))
  })

  it.each([
    { outcome: "succeeds", status: 204, draft: "Second thought" },
    { outcome: "fails", status: 503, draft: "First thought\n\nSecond thought" },
  ])("keeps text typed while a send is pending when the send $outcome", async ({ outcome, status, draft }) => {
    let answer!: (response: Response) => void
    answerSend = () => new Promise((resolve) => { answer = resolve })
    await openThread(`typing-${outcome}`)
    typeAndSend("First thought")
    await waitFor(() => expect(sends()).toHaveLength(1))
    const field = screen.getByRole("textbox", { name: "Message" })
    expect(field).toHaveValue("")
    fireEvent.change(field, { target: { value: "Second thought" } })

    answer(new Response(status === 204 ? null : "{}", { status }))

    // Send is enabled again only once the pending send has settled
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeEnabled())
    expect(field).toHaveValue(draft)
  })

  it("queues a follow-up at the engine while running and lists it until the agent reads it", async () => {
    await openThread("following")
    socket().emit("following", { type: "turn.started", turn: "t2" })
    fireEvent.click(await screen.findByRole("radio", { name: "Follow up" }))
    typeAndSend("Then summarize")

    await waitFor(() => expect(sends()).toEqual([{ text: "Then summarize", images: [], mode: "followUp" }]))
    socket().emit("following", { type: "pending.updated", pending: [{ id: "p1", delivery: "queue", text: "Then summarize", at }] })
    expect(await screen.findByRole("region", { name: "Follow-ups" })).toHaveTextContent("Then summarize")

    socket().emit("following", { type: "pending.updated", pending: [] })
    await waitFor(() => expect(screen.queryByRole("region", { name: "Follow-ups" })).toBeNull())
  })

  it("shows an error notice arriving on the open thread", async () => {
    await openThread("noticing")
    const text = "The queued message \"Then summarize\" could not start: no model"

    socket().emit("noticing", {
      type: "item.added",
      item: { id: "n1", turn: "t2", at, type: "notice", origin: { kind: "harness" }, level: "error", text },
    })

    expect(await screen.findByRole("alert")).toHaveTextContent(text)
  })

  it("interrupts the turn and puts waiting messages back into the draft", async () => {
    await openThread("stopping")
    socket().emit("stopping", { type: "turn.started", turn: "t2" })
    socket().emit("stopping", { type: "pending.updated", pending: [{ id: "p1", delivery: "queue", text: "Afterwards, commit", at }] })

    fireEvent.click(await screen.findByRole("button", { name: "Stop" }))

    await waitFor(() => expect(writes.map((write) => write.route)).toEqual(["/pending/p1/take-back", "/interrupt"]))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("Afterwards, commit"))
  })

  async function stopWithWaitingMessage(threadId: string) {
    await openThread(threadId)
    socket().emit(threadId, { type: "turn.started", turn: "t2" })
    socket().emit(threadId, { type: "pending.updated", pending: [{ id: "p1", delivery: "queue", text: "The waiting text", at }] })
    fireEvent.click(await screen.findByRole("button", { name: "Stop" }))
    await waitFor(() => expect(writes.map((write) => write.route)).toEqual(["/pending/p1/take-back", "/interrupt"]))
  }

  it("keeps the shown text of a waiting message whose take-back failed before the interrupt", async () => {
    answerTakeBack = () => new Response("{}", { status: 503 })
    await stopWithWaitingMessage("stopping-badly")
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("The waiting text"))
  })

  it("keeps the text of a message the harness has but its agent did not read", async () => {
    answerTakeBack = () => new Response("{}", { status: 409 })
    await stopWithWaitingMessage("stopping-unread")
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("The waiting text"))
  })

  it("puts back nothing the agent already read", async () => {
    answerTakeBack = () => new Response("{}", { status: 404 })
    await stopWithWaitingMessage("stopping-late")
    expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("")
  })

  it("shows a waiting skill message as the call the user typed, also back in the draft", async () => {
    const sent = '<skill name="review" location="/skills/review/SKILL.md">\nReferences are relative to /skills/review.\n\nRead it all.\n</skill>\n\nthe diff'
    answerTakeBack = () => jsonResponse({ text: sent, images: [] })
    await openThread("waiting-skill")
    socket().emit("waiting-skill", { type: "turn.started", turn: "t2" })
    socket().emit("waiting-skill", { type: "pending.updated", pending: [{ id: "p1", delivery: "queue", text: sent, at }] })
    expect(await screen.findByText("$review the diff")).toBeInTheDocument()

    fireEvent.click(await screen.findByRole("button", { name: "Stop" }))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("$review the diff"))
  })

  it("puts the images of a waiting message back into the draft with its text", async () => {
    answerTakeBack = () => jsonResponse({ text: "Look at this", images: [{ mimeType: "image/png", data: "AQID" }] })
    await stopWithWaitingMessage("stopping-images")
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("Look at this"))
    expect(within(screen.getByRole("list", { name: "Attached files" })).getAllByRole("listitem")).toHaveLength(1)
  })

  it("puts a held message back into the draft on Stop, its images included", async () => {
    await openThread("stopping-held")
    socket().emit("stopping-held", { type: "turn.started", turn: "t2" })
    const stop = await screen.findByRole("button", { name: "Stop" })
    const { result: followUps } = renderHook(() => useThreadFollowUps("stopping-held"))
    answerSend = () => new Response(JSON.stringify({ detail: { code: "engine_outdated", message: "The engine must be updated first" } }), { status: 503 })
    await act(() => followUps.current.send("Look at this", [{ mimeType: "image/png", data: "AQID" }], "followUp"))

    fireEvent.click(stop)

    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("Look at this"))
    expect(within(screen.getByRole("list", { name: "Attached files" })).getAllByRole("listitem")).toHaveLength(1)
  })

  it("changes the thread's model from the harness catalog, keeping a thinking level the model offers", async () => {
    await openThread("model")
    fireEvent.click(await screen.findByRole("button", { name: /^Model: / }))
    fireEvent.change(screen.getByRole("searchbox", { name: "Search models" }), { target: { value: "gp" } })
    fireEvent.click(await screen.findByRole("button", { name: "GPT" }))

    await waitFor(() => expect(writes).toEqual([
      { method: "PUT", route: "/model", body: { model: { harness: "pi-bare", model: "openai/gpt", thinking: null } } },
    ]))
  })

  it("records a session opened from the list as `first` and `complete`, a message sent in it as `own_message` and `first_output`", async () => {
    startPageRecording()
    const recorded: string[] = []
    const expectRecorded = (...names: string[]) => waitFor(() => {
      recorded.push(...takeRecords().map((record) => record.name!))
      expect(recorded).toEqual(expect.arrayContaining(names))
    })

    startSessionOpening("recorded")
    await openThread("recorded")
    await expectRecorded("open_session.first", "open_session.complete")

    typeAndSend("And now?")
    await waitFor(() => expect(sends()).toHaveLength(1))
    socket().emit("recorded", { type: "turn.started", turn: "t2" })
    socket().emit("recorded", { type: "item.added", item: { id: "u2", turn: "t2", at, type: "user", content: [{ type: "text", text: "And now?" }] } })
    await expectRecorded("send.own_message")
    expect(recorded).not.toContain("send.first_output")

    socket().emit("recorded", { type: "item.added", item: { id: "a2", turn: "t2", at, type: "assistant", text: "Now it is done." } })
    await expectRecorded("send.first_output")
  })

  it("shows the thread reconnecting after a dropped socket, then every event once after the reopen", async () => {
    const toolCall = (name: string) => engineEvent("resuming", {
      type: "item.added", item: { id: name, turn: "t2", at, type: "tool_call", callId: name, name, input: {} },
    })
    await openThread("resuming")
    const droppedSocket = socket()
    droppedSocket.emit("resuming", { type: "turn.started", turn: "t2" })
    const [firstSeen, lastSeen] = [toolCall("event-1"), toolCall("event-2")]
    droppedSocket.deliver([firstSeen, lastSeen])
    await screen.findByRole("button", { name: /2 steps.*event-2/ })

    droppedSocket.drop()
    expect(await screen.findByRole("status", { name: "Thread connection" })).toHaveTextContent("Reconnecting")
    const missed = [toolCall("event-3"), toolCall("event-4")]

    await waitFor(() => expect(FakeSocket.instances.at(-1)).not.toBe(droppedSocket), { timeout: RECONNECT_WAIT_MS })
    const reopenedSocket = socket()
    await waitFor(() => expect(reopenedSocket.subscribes).toEqual([{ threadId: "resuming", cursor: lastSeen.cursor }]))
    reopenedSocket.deliver([lastSeen, ...missed])

    fireEvent.click(await screen.findByRole("button", { name: /4 steps/, expanded: false }))
    for (const name of ["event-1", "event-2", "event-3", "event-4"]) expect(screen.getAllByRole("button", { name: new RegExp(`^(Running )?${name}$`) })).toHaveLength(1)
    await waitFor(() => expect(screen.queryByRole("status", { name: "Thread connection" })).toBeNull())
  }, RECONNECT_WAIT_MS * 2)
})
