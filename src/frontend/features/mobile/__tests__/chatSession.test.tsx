// The phone's chat session at 390x844 against a fake backend (chat stream, chat history, models and settings routes faked at fetch):
// a sent turn streams its reply into the view and is saved with both messages; an interrupted reply keeps what arrived and
// is saved as such; a failed save is shown and the exchange stays.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import type { Message, ModelsResponse } from "@/lib/domain/types"
import { ChatConversation } from "../chat/ChatConversation"
import { beginChat } from "../chat/newChat"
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

const stored = new Map<string, string>()
const chatStreams: FakeChatStream[] = []
const chatRequests: Record<string, unknown>[] = []
let isSaveFailing = false
const historySaves: { messages: Message[]; chat_id: string | null; title: string | null }[] = []

/** How the fake backend answers an upload. */
let answerUpload: () => Promise<Response>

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
  if (path.startsWith("/api/chat-histories/") && request.method === "GET") {
    return jsonResponse({ messages: path.endsWith(HISTORY_FILE) ? savedMessages : [], chat_id: "chat-1", title: "Notes", usage: null, filename: HISTORY_FILE })
  }
  if (path.startsWith("/api/chat-histories/") && request.method === "PUT") {
    historySaves.push(await request.json())
    if (isSaveFailing) return new Response(JSON.stringify({ detail: "disk full" }), { status: 500, headers: { "Content-Type": "application/json" } })
    return jsonResponse({ status: "ok", filename: HISTORY_FILE })
  }
  if (path === "/api/files/upload") return answerUpload()
  throw new Error(`Unexpected request ${request.method} ${path}`)
}

function PhoneChat({ historyFile = HISTORY_FILE }: { historyFile?: string }) {
  return <ChatConversation session={useChatSession(historyFile)} />
}

async function openChatAndSend(text: string): Promise<FakeChatStream> {
  render(<PhoneChat />)
  await screen.findByText("Four.")
  await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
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

  it("folds the model's reasoning away and keeps it in the saved reply", async () => {
    const stream = await openChatAndSend("Think first")
    stream.emit("token", "<thought>\ndata: secret plan")
    await screen.findByRole("button", { name: /Thinking/ })
    stream.emit("token", "\ndata: </thought>The answer")
    stream.emit("done", "")
    stream.end()
    expect(await screen.findByText("The answer")).toBeInTheDocument()
    expect(screen.queryByText(/secret plan|thought>/)).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: /Thinking/ }))
    expect(await screen.findByText("secret plan")).toBeInTheDocument()
    await waitFor(() => expect(historySaves).toHaveLength(1))
    expect(historySaves[0].messages.at(-1)?.content).toBe("<thought>\nsecret plan\n</thought>The answer")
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

  it("puts a new chat's first message and its files back into the composer when the upload fails", async () => {
    answerUpload = async () => { throw new TypeError("connection lost") }
    const file = new File(["x"], "notes.txt", { type: "text/plain" })
    const historyFile = await beginChat({ text: "Read this", files: [file] }, "openai/gpt", null)
    render(<PhoneChat historyFile={historyFile} />)

    expect(await screen.findByDisplayValue("Read this")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Remove notes.txt" })).toBeInTheDocument()
    expect(chatRequests).toHaveLength(0)
  })

  it("keeps a new chat's first message through a reload during the upload", async () => {
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => { stored.set(key, value) },
      removeItem: (key: string) => { stored.delete(key) },
    })
    answerUpload = () => new Promise<Response>(() => {})
    const historyFile = await beginChat({ text: "Read this", files: [new File(["x"], "notes.txt", { type: "text/plain" })] }, "openai/gpt", null)
    const first = render(<PhoneChat historyFile={historyFile} />)
    await screen.findByPlaceholderText("Sending…")
    expect(stored.get(`mobile-draft:chat:${historyFile}`)).toBe("Read this")
    first.unmount()
  })

  it("sends nothing once the chat was left during the upload, and gives the message back", async () => {
    const upload = Promise.withResolvers<Response>()
    answerUpload = () => upload.promise
    const historyFile = await beginChat({ text: "Read this", files: [new File(["x"], "cat.gif", { type: "image/gif" })] }, "openai/gpt", null)
    historySaves.length = 0
    const first = render(<PhoneChat historyFile={historyFile} />)
    await screen.findByPlaceholderText("Sending…")
    expect(screen.getByText("Read this")).toBeInTheDocument()
    first.unmount()
    render(<PhoneChat historyFile={historyFile} />)
    upload.resolve(jsonResponse({ name: "cat.gif", path: "/uploads/cat.gif", mime: "image/gif", url: "/uploads/cat.gif" }))
    expect(await screen.findByDisplayValue("Read this")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Remove cat.gif" })).toBeInTheDocument()
    expect(chatRequests).toHaveLength(0)
    expect(historySaves).toHaveLength(0)
  })

  it("uploads several files one after another", async () => {
    const uploads: PromiseWithResolvers<Response>[] = []
    answerUpload = () => { uploads.push(Promise.withResolvers<Response>()); return uploads.at(-1)!.promise }
    const answer = (name: string) => jsonResponse({ name, path: `/uploads/${name}`, mime: "image/gif", url: `/uploads/${name}` })
    render(<PhoneChat />)
    await screen.findByText("Four.")
    await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
    fireEvent.change(screen.getByRole("textbox", { name: "Message" }), { target: { value: "Look" } })
    fireEvent.change(screen.getByLabelText("Files to attach"), { target: { files: ["a.gif", "b.gif"].map((name) => new File(["x"], name, { type: "image/gif" })) } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    await waitFor(() => expect(uploads).toHaveLength(1))
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(uploads).toHaveLength(1)
    uploads[0].resolve(answer("img-01.gif"))
    await waitFor(() => expect(uploads).toHaveLength(2))
    uploads[1].resolve(answer("img-02.gif"))
    await waitFor(() => expect(chatRequests).toHaveLength(1))
    expect(chatRequests[0].img_paths).toHaveLength(2)
  })

  it("keeps what is typed while a message is still on its way", async () => {
    const upload = Promise.withResolvers<Response>()
    answerUpload = () => upload.promise
    render(<PhoneChat />)
    await screen.findByText("Four.")
    await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
    const field = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Message" })
    fireEvent.change(field, { target: { value: "Look" } })
    fireEvent.change(screen.getByLabelText("Files to attach"), { target: { files: [new File(["x"], "cat.gif", { type: "image/gif" })] } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    fireEvent.change(field, { target: { value: "and then" } })
    upload.resolve(jsonResponse({ name: "cat.gif", path: "/uploads/cat.gif", mime: "image/gif", url: "/uploads/cat.gif" }))

    await waitFor(() => expect(chatRequests).toHaveLength(1))
    expect(chatRequests[0]).toMatchObject({ user_msg: "Look" })
    expect(field.value).toBe("and then")
    expect(screen.queryByRole("button", { name: "Remove cat.gif" })).toBeNull()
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
