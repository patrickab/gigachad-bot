// The phone's chat session at 390x844 against a fake backend (chat stream, chat history, models and settings routes faked at fetch):
// a sent turn streams its reply into the view and is saved with both messages; an interrupted reply keeps what arrived and
// is saved as such; a failed save is shown and the exchange stays.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import type { Message, ModelsResponse } from "@/lib/domain/types"
import { ChatConversation } from "../chat/ChatConversation"
import { useChatSession } from "../chat/useChatSession"
import { loadUserSettings } from "@/lib/settings/userSettings"

const PHONE_WIDTH_PX = 390
const PHONE_HEIGHT_PX = 844
const HISTORY_FILE = "notes.json"

const savedMessages: Message[] = [
  { role: "user", content: "What is two plus two?" },
  { role: "assistant", content: "Four." },
]

const catalog: ModelsResponse = {
  ollama: [],
  providers: [{ label: "OpenAI", provider_id: "openai", models: ["gpt"], source: null }],
  unavailable: [],
  defaults: { small_model: "openai/gpt", vision_model: "openai/gpt" },
  tab_order: [],
} as unknown as ModelsResponse

/** The chat stream's body: SSE frames pushed by the test, ended by it or by the request's abort. */
class FakeChatStream {
  private controller!: ReadableStreamDefaultController<Uint8Array>
  readonly body = new ReadableStream<Uint8Array>({ start: (controller) => { this.controller = controller } })

  constructor(signal: AbortSignal) {
    // A browser's abort error is a DOMException, which is an Error there (not in jsdom)
    signal.addEventListener("abort", () => this.controller.error(Object.assign(new Error("aborted"), { name: "AbortError" })))
  }

  emit(event: string, data: string) {
    this.controller.enqueue(new TextEncoder().encode(`event: ${event}\ndata: ${data}\n\n`))
  }

  end() {
    this.controller.close()
  }
}

const chatStreams: FakeChatStream[] = []
const chatRequests: Record<string, unknown>[] = []
let isSaveFailing = false
const historySaves: { messages: Message[]; chat_id: string | null; title: string | null }[] = []

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const request = input instanceof Request ? input : new Request(String(input), init)
  const path = new URL(request.url).pathname
  if (path === "/api/models") return jsonResponse(catalog)
  if (path === "/api/settings") return jsonResponse({ last_model: "openai/gpt" })
  if (path === "/api/chat") {
    chatRequests.push(await request.json())
    const stream = new FakeChatStream(request.signal)
    chatStreams.push(stream)
    return new Response(stream.body, { status: 200, headers: { "Content-Type": "text/event-stream" } })
  }
  if (path === `/api/chat-histories/${HISTORY_FILE}` && request.method === "GET") {
    return jsonResponse({ messages: savedMessages, chat_id: "chat-1", title: "Notes", usage: null, filename: HISTORY_FILE })
  }
  if (path === `/api/chat-histories/${HISTORY_FILE}` && request.method === "PUT") {
    historySaves.push(await request.json())
    if (isSaveFailing) return new Response(JSON.stringify({ detail: "disk full" }), { status: 500, headers: { "Content-Type": "application/json" } })
    return jsonResponse({ status: "ok", filename: HISTORY_FILE })
  }
  throw new Error(`Unexpected request ${request.method} ${path}`)
}

function PhoneChat() {
  return <ChatConversation session={useChatSession(HISTORY_FILE)} />
}

async function openChatAndSend(text: string): Promise<FakeChatStream> {
  render(<PhoneChat />)
  await screen.findByText("Four.")
  await screen.findByRole("option", { name: "gpt" })
  fireEvent.change(screen.getByRole("textbox", { name: "Message" }), { target: { value: text } })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
  await waitFor(() => expect(chatStreams).toHaveLength(1))
  return chatStreams[0]
}

beforeAll(() => {
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
  Object.defineProperty(window, "innerWidth", { configurable: true, value: PHONE_WIDTH_PX })
  Object.defineProperty(window, "innerHeight", { configurable: true, value: PHONE_HEIGHT_PX })
  window.dispatchEvent(new Event("resize"))
})

beforeEach(() => loadUserSettings())

afterEach(() => {
  isSaveFailing = false
  chatStreams.length = 0
  chatRequests.length = 0
  historySaves.length = 0
})

describe("the phone's chat session", () => {
  it("streams the reply into the view and saves the chat with both messages", async () => {
    const stream = await openChatAndSend("And three plus three?")
    expect(chatRequests[0]).toMatchObject({
      model: "openai/gpt", chat_id: "chat-1", user_msg: "And three plus three?",
      messages: [{ role: "user", content: "What is two plus two?" }, { role: "assistant", content: "Four." }],
    })

    stream.emit("token", "Six")
    expect(await screen.findByText("Six")).toBeInTheDocument()
    stream.emit("token", ", of course.")
    stream.emit("done", "")
    stream.end()

    expect(await screen.findByText("Six, of course.")).toBeInTheDocument()
    await waitFor(() => expect(historySaves).toHaveLength(1))
    expect(historySaves[0]).toMatchObject({
      chat_id: "chat-1",
      title: "Notes",
      messages: [...savedMessages, { role: "user", content: "And three plus three?" }, { role: "assistant", content: "Six, of course." }],
    })
  })

  it("keeps the partial reply when interrupted, offers no steer, and saves it", async () => {
    const stream = await openChatAndSend("Write a long poem")
    stream.emit("token", "Roses are red")
    expect(await screen.findByText("Roses are red")).toBeInTheDocument()
    expect(screen.queryByRole("radio", { name: "Steer" })).toBeNull()
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()

    fireEvent.click(screen.getByRole("button", { name: "Stop" }))

    await waitFor(() => expect(historySaves).toHaveLength(1))
    expect(historySaves[0].messages.slice(-2)).toEqual([
      { role: "user", content: "Write a long poem" },
      { role: "assistant", content: "Roses are red" },
    ])
    expect(screen.getByText("Roses are red")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Stop" })).toBeNull()
  })

  it("says that a save failed and keeps the exchange on screen", async () => {
    isSaveFailing = true
    const stream = await openChatAndSend("And three plus three?")
    stream.emit("token", "Six.")
    stream.emit("done", "")
    stream.end()

    expect(await screen.findByText(/could not be saved.*disk full/)).toBeInTheDocument()
    expect(historySaves).toHaveLength(1)
    expect(screen.getByText("And three plus three?")).toBeInTheDocument()
    expect(screen.getByText("Six.")).toBeInTheDocument()
  })
})
