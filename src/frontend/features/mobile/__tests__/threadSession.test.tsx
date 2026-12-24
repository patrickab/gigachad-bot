// The phone's thread session at 390x844 against a fake backend (thread routes faked at fetch, the thread socket faked
// as lib/client's stream tests do): the transcript lists tool calls as one line that opens on tap, the composer sends a
// prompt when idle, steers or holds a follow-up while running, interrupts, and the picker changes the model.
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { EngineEvent, Harness, ThreadSummary, TranscriptItem } from "@/lib/domain/threads"
import { ThreadConversation } from "../thread/ThreadConversation"

/** An engine event without the fields the fake socket fills in. */
type EventBody = EngineEvent extends infer Event ? (Event extends unknown ? Omit<Event, "cursor" | "session" | "at"> : never) : never

const PHONE_WIDTH_PX = 390
const PHONE_HEIGHT_PX = 844
const at = "2026-01-01T00:00:00Z"
let cursor = 0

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

  emit(threadId: string, event: EventBody) {
    cursor += 1
    const frame = { type: "event", threadId, event: { ...event, cursor: `c${cursor}`, session: threadId, at } }
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }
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

/** The writes the fake backend received, as `<method> <route> <body>`. */
const writes: { method: string; route: string; body: unknown }[] = []

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const request = input instanceof Request ? input : new Request(String(input), init)
  const path = new URL(request.url).pathname
  if (path.endsWith("/threads/harnesses")) return jsonResponse([harness])
  const [, threadId, route = ""] = path.match(/\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  if (!threadId) throw new Error(`Unexpected request ${path}`)
  if (request.method !== "GET") {
    writes.push({ method: request.method, route, body: JSON.parse((await request.text()) || "null") })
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

  it("holds a follow-up while running and sends it as a prompt once the turn ends", async () => {
    await openThread("following")
    socket().emit("following", { type: "turn.started", turn: "t2" })
    fireEvent.click(await screen.findByRole("radio", { name: "Follow up" }))
    typeAndSend("Then summarize")

    expect(await screen.findByRole("list", { name: "Queued follow-ups" })).toHaveTextContent("Then summarize")
    expect(sends()).toEqual([])

    socket().emit("following", { type: "turn.ended", turn: "t2", result: { status: "completed", usage: null } })
    await waitFor(() => expect(sends()).toEqual([{ text: "Then summarize", images: [], mode: "prompt" }]))
  })

  it("interrupts the turn and puts held follow-ups back into the draft", async () => {
    await openThread("stopping")
    socket().emit("stopping", { type: "turn.started", turn: "t2" })
    fireEvent.click(await screen.findByRole("radio", { name: "Follow up" }))
    typeAndSend("Afterwards, commit")
    await screen.findByRole("list", { name: "Queued follow-ups" })

    fireEvent.click(screen.getByRole("button", { name: "Stop" }))

    await waitFor(() => expect(writes.map((write) => write.route)).toEqual(["/interrupt"]))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("Afterwards, commit"))
    expect(screen.queryByRole("list", { name: "Queued follow-ups" })).toBeNull()
  })

  it("changes the thread's model from the harness catalog, keeping a thinking level the model offers", async () => {
    await openThread("model")
    const picker = screen.getByRole("combobox", { name: "Model" })
    await waitFor(() => expect(within(picker).getByRole("option", { name: "GPT" })).toBeInTheDocument())

    fireEvent.change(picker, { target: { value: JSON.stringify(["pi-bare", "openai/gpt"]) } })

    await waitFor(() => expect(writes).toEqual([
      { method: "PUT", route: "/model", body: { model: { harness: "pi-bare", model: "openai/gpt", thinking: null } } },
    ]))
  })
})
