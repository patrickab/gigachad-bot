// The phone's chat session against a fake backend, which refuses a save over another revision as the real one does.
import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import type { UserSettingsData } from "@/lib/client"
import type { Message, ModelsResponse } from "@/lib/domain/types"
import { ChatConversation } from "../chat/ChatConversation"
import { beginChat } from "../chat/newChat"
import { useChatSession } from "../chat/useChatSession"
import { MobileScreen } from "../MobileScreen"

const { announceChatWrite, changeFeed } = await vi.hoisted(() => import("@/__tests__/fakeChangeFeed"))
vi.mock("@/lib/client/streams/changes", changeFeed)
vi.mock("next/navigation", () => ({ useRouter: () => ({ back: vi.fn() }), usePathname: () => "/m/chat" }))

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

class FakeChatStream {
  private controller!: ReadableStreamDefaultController<Uint8Array>
  readonly body = new ReadableStream<Uint8Array>({ start: (controller) => { this.controller = controller } })

  constructor(signal: AbortSignal) {
    // A browser's abort error is a DOMException, which is an Error there (not in jsdom)
    signal.addEventListener("abort", () => this.controller.error(Object.assign(new Error("aborted"), { name: "AbortError" })))
  }

  emit(event: string, data: string) {
    const dataLines = data.split("\n").map((line) => `data: ${line}\n`).join("")
    this.controller.enqueue(new TextEncoder().encode(`event: ${event}\n${dataLines}\n`))
  }

  end() {
    this.controller.close()
  }
}

const chatStreams: FakeChatStream[] = []
const chatRequests: Record<string, unknown>[] = []
const DEFAULT_SETTINGS: UserSettingsData = { last_model: "openai/gpt" }
let storedSettings = DEFAULT_SETTINGS
let isSaveFailing = false
let isReadFailing = false
let storedMessages = savedMessages
let storedRevision = 1
let saveGate: Promise<void> = Promise.resolve()
/** What the next read waits for before it is answered, with what the chat held when asked. */
let nextReadGate: Promise<void> | null = null
const historySaves: { messages: Message[]; chat_id: string | null; title: string | null; expected_revision: string | null }[] = []

let answerUpload: () => Promise<Response>

function storeMessages(messages: Message[]) {
  storedMessages = messages
  storedRevision += 1
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const request = input instanceof Request ? input : new Request(String(input), init)
  const path = new URL(request.url).pathname
  if (path === "/api/models") return jsonResponse(catalog)
  if (path === "/api/settings") return jsonResponse(storedSettings)
  if (path === "/api/chat") {
    chatRequests.push(await request.json())
    // Not `request.signal`: Node links it to this one only weakly, so once `request` is collected no abort arrives, and the
    // turn that never ends keeps every later test from opening the chat
    if (!init?.signal) throw new Error("A chat request needs the signal that aborts it")
    const stream = new FakeChatStream(init.signal)
    chatStreams.push(stream)
    return new Response(stream.body, { status: 200, headers: { "Content-Type": "text/event-stream" } })
  }
  if (path.startsWith("/api/chat-histories/") && request.method === "GET") {
    if (isReadFailing) return jsonResponse({ detail: "disk gone" }, 500)
    const messages = path.endsWith(HISTORY_FILE) ? storedMessages : []
    const response = jsonResponse({ messages, chat_id: "chat-1", title: "Notes", usage: null, filename: HISTORY_FILE, revision: String(storedRevision) })
    const gate = nextReadGate
    nextReadGate = null
    await gate
    return response
  }
  if (path.startsWith("/api/chat-histories/") && request.method === "PUT") {
    const save = await request.json()
    historySaves.push(save)
    await saveGate
    if (isSaveFailing) return jsonResponse({ detail: "disk full" }, 500)
    const isNewChat = !path.endsWith(HISTORY_FILE)
    if (isNewChat) return jsonResponse({ status: "ok", filename: HISTORY_FILE, revision: "1" })
    if (save.expected_revision !== String(storedRevision)) return jsonResponse({ detail: "The chat changed" }, 412)
    storeMessages(save.messages)
    return jsonResponse({ status: "ok", filename: HISTORY_FILE, revision: String(storedRevision) })
  }
  if (path === "/api/files/upload") return answerUpload()
  if (path === "/api/chat/tools") return jsonResponse(["web_search", "web_fetch", "show_plot", "memory_read"])
  if (path === "/api/fileviewer/text") return jsonResponse({ content: "The plan as it is now" })
  throw new Error(`Unexpected request ${request.method} ${path}`)
}

function PhoneChat({ historyFile = HISTORY_FILE }: { historyFile?: string }) {
  const session = useChatSession(historyFile)
  return <MobileScreen title="Chat" back="/m/sessions"><ChatConversation session={session} /></MobileScreen>
}

async function sendMessage(text: string): Promise<FakeChatStream> {
  const streamCount = chatStreams.length
  fireEvent.change(screen.getByRole("textbox", { name: "Message" }), { target: { value: text } })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
  await waitFor(() => expect(chatStreams).toHaveLength(streamCount + 1))
  return chatStreams[streamCount]
}

async function openChatAndSend(text: string): Promise<FakeChatStream> {
  render(<PhoneChat />)
  await screen.findByText("Four.")
  await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
  return sendMessage(text)
}

function finishReply(stream: FakeChatStream, text: string) {
  stream.emit("token", text)
  stream.emit("done", "")
  stream.end()
}

/** End the reply and wait for its save, which would otherwise land in the next test's chat. */
async function endWithSave(stream: FakeChatStream) {
  finishReply(stream, "Done.")
  await waitFor(() => expect(storedMessages.at(-1)?.content).toMatch(/Done\.$/))
}

/** Let the save of a question wait until the returned function is called. */
function holdSaves(): () => void {
  const save = Promise.withResolvers<void>()
  saveGate = save.promise
  return save.resolve
}

function turn(question: string, answer: string): Message[] {
  return [{ role: "user", content: question }, { role: "assistant", content: answer }]
}

function shownMessages(): (string | null)[] {
  return Array.from(screen.getByRole("list", { name: "Chat" }).children, (item) => item.textContent)
}

async function expectShown(messages: Message[]) {
  await waitFor(() => {
    const shown = shownMessages()
    expect(shown).toHaveLength(messages.length)
    messages.forEach(({ content }, index) => expect(shown[index]).toContain(content))
  })
}

beforeAll(() => {
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
  Object.defineProperty(window, "innerWidth", { configurable: true, value: PHONE_WIDTH_PX })
  Object.defineProperty(window, "innerHeight", { configurable: true, value: PHONE_HEIGHT_PX })
  window.dispatchEvent(new Event("resize"))
})

afterEach(() => {
  storedSettings = DEFAULT_SETTINGS
  isSaveFailing = false
  isReadFailing = false
  storedMessages = savedMessages
  storedRevision = 1
  saveGate = Promise.resolve()
  nextReadGate = null
  chatStreams.length = 0
  chatRequests.length = 0
  historySaves.length = 0
})

// jsdom has no layout: the test sets the scroller's height and reports the resize itself
describe("the chat's newest line", () => {
  const CONTENT_HEIGHT_PX = 2000
  const VIEW_HEIGHT_PX = 600
  const SHRUNK_VIEW_HEIGHT_PX = 400
  const originalResizeObserver = globalThis.ResizeObserver
  let viewHeightPx = VIEW_HEIGHT_PX
  const observers: { observed: Set<Element>; report: () => void }[] = []

  beforeEach(() => {
    viewHeightPx = VIEW_HEIGHT_PX
    vi.stubGlobal("ResizeObserver", class {
      observed = new Set<Element>()
      constructor(readonly report: () => void) { observers.push(this) }
      observe(element: Element) { this.observed.add(element) }
      unobserve(element: Element) { this.observed.delete(element) }
      disconnect() { this.observed.clear() }
    })
  })

  afterEach(() => {
    observers.length = 0
    vi.stubGlobal("ResizeObserver", originalResizeObserver)
  })

  async function openLongChat(): Promise<HTMLElement> {
    render(<PhoneChat />)
    const scroller = screen.getByRole("list", { name: "Chat" }).parentElement!
    let scrollTop = 0
    Object.defineProperties(scroller, {
      scrollHeight: { get: () => CONTENT_HEIGHT_PX },
      clientHeight: { get: () => viewHeightPx },
      scrollTop: { get: () => scrollTop, set: (top: number) => { scrollTop = Math.min(top, CONTENT_HEIGHT_PX - viewHeightPx) } },
    })
    await screen.findByText("Four.")
    return scroller
  }

  function shrinkView(scroller: HTMLElement) {
    viewHeightPx = SHRUNK_VIEW_HEIGHT_PX
    act(() => observers.filter(({ observed }) => observed.has(scroller)).forEach(({ report }) => report()))
  }

  it("stays in view when the message field grows", async () => {
    const scroller = await openLongChat()
    expect(scroller.scrollTop).toBe(CONTENT_HEIGHT_PX - VIEW_HEIGHT_PX)
    shrinkView(scroller)
    expect(scroller.scrollTop).toBe(CONTENT_HEIGHT_PX - SHRUNK_VIEW_HEIGHT_PX)
  })

  it("does not pull back a reader who scrolled up", async () => {
    const scroller = await openLongChat()
    scroller.scrollTop = 300
    fireEvent.scroll(scroller)
    shrinkView(scroller)
    expect(scroller.scrollTop).toBe(300)
  })
})

describe("the phone's chat session", () => {
  it("has the user's default model selected when opened without cached settings", async () => {
    render(<PhoneChat />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
  })

  it("streams the reply into the view and saves the chat with both messages", async () => {
    const stream = await openChatAndSend("And three plus three?")
    expect(chatRequests[0]).toMatchObject({
      model: "openai/gpt", chat_id: "chat-1", user_msg: "And three plus three?", draws_diagrams: true,
      messages: [{ role: "user", content: "What is two plus two?" }, { role: "assistant", content: "Four." }],
    })

    stream.emit("token", "Six")
    expect(await screen.findByText("Six")).toBeInTheDocument()
    stream.emit("token", ", of course.")
    stream.emit("done", "")
    stream.end()

    expect(await screen.findByText("Six, of course.")).toBeInTheDocument()
    await waitFor(() => expect(historySaves).toHaveLength(2))
    expect(historySaves[1]).toMatchObject({
      chat_id: "chat-1",
      title: "Notes",
      messages: [...savedMessages, { role: "user", content: "And three plus three?" }, { role: "assistant", content: "Six, of course." }],
    })
  })

  it("has the question stored with an empty answer while the reply streams", async () => {
    const stream = await openChatAndSend("And three plus three?")
    await waitFor(() => expect(storedMessages).toEqual([...savedMessages, ...turn("And three plus three?", "")]))
    await endWithSave(stream)
    expect(storedMessages).toEqual([...savedMessages, ...turn("And three plus three?", "Done.")])
    await expectShown(storedMessages)
  })

  it("lets the model call the tools the user last chose", async () => {
    const known = ["web_search", "web_fetch", "show_plot", "memory_read"]
    storedSettings = { ...DEFAULT_SETTINGS, enabled_tools: { enabled: ["web_fetch", "memory_read"], known } }
    const stream = await openChatAndSend("Read that page")
    expect(chatRequests[0].tools).toEqual(["web_fetch", "memory_read"])
    await endWithSave(stream)
  })

  it("sends the user's image and search settings with a question", async () => {
    storedSettings = { ...DEFAULT_SETTINGS, downscale_images: false, search_domain: "a.org", search_system_instructions: "Be brief" }
    const stream = await openChatAndSend("Search that")
    expect(chatRequests[0]).toMatchObject({ downscale_images: false, tool_options: { search_domain: "a.org", search_system_instructions: "Be brief" } })
    await endWithSave(stream)
  })

  it("sends what an attached document holds now, not its stored text", async () => {
    const plan = { name: "plan.md", mime: "text/markdown", url: "", active: true, vaultPath: "project/p/document/plan.md", content: "The old plan" }
    storedMessages = [{ ...savedMessages[0], attachments: [plan], hiddenContent: "The old plan" }, savedMessages[1]]
    const stream = await openChatAndSend("What changed?")
    const [question] = chatRequests[0].messages as { content: string }[]
    expect(question.content).toContain("The plan as it is now")
    expect(question.content).not.toContain("The old plan")
    await endWithSave(stream)
  })

  it("folds the model's reasoning away and keeps it in the saved reply", async () => {
    const stream = await openChatAndSend("Think first")
    stream.emit("token", "<thought>\nsecret plan")
    await screen.findByRole("button", { name: /Thinking/ })
    stream.emit("token", "\n</thought>The answer")
    stream.emit("done", "")
    stream.end()
    expect(await screen.findByText("The answer")).toBeInTheDocument()
    expect(screen.queryByText(/secret plan|thought>/)).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: /Thinking/ }))
    expect(await screen.findByText("secret plan")).toBeInTheDocument()
    await waitFor(() => expect(historySaves).toHaveLength(2))
    expect(historySaves[1].messages.at(-1)?.content).toBe("<thought>\nsecret plan\n</thought>The answer")
  })

  it("keeps the partial reply when interrupted, offers no steer, and saves it", async () => {
    const stream = await openChatAndSend("Write a long poem")
    stream.emit("token", "Roses are red")
    expect(await screen.findByText("Roses are red")).toBeInTheDocument()
    expect(screen.queryByRole("radio", { name: "Steer" })).toBeNull()
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()

    fireEvent.click(screen.getByRole("button", { name: "Stop" }))

    await waitFor(() => expect(historySaves).toHaveLength(2))
    expect(historySaves[1].messages.slice(-2)).toEqual([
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
    answerUpload = () => new Promise<Response>(() => {})
    const historyFile = await beginChat({ text: "Read this", files: [new File(["x"], "notes.txt", { type: "text/plain" })] }, "openai/gpt", null)
    const first = render(<PhoneChat historyFile={historyFile} />)
    await screen.findByPlaceholderText("Sending…")
    expect(localStorage.getItem(`mobile-draft:chat:${historyFile}`)).toBe("Read this")
    expect(localStorage.getItem(`mobile-draft-model:chat:${historyFile}`)).toBe("openai/gpt")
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
    await endWithSave(chatStreams[0])
  })

  it("does not send an answered image again after another device's turns joined the chat", async () => {
    answerUpload = async () => jsonResponse({ name: "cat.gif", path: "/uploads/cat.gif", mime: "image/gif", url: "/uploads/cat.gif" })
    render(<PhoneChat />)
    await screen.findByText("Four.")
    await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
    fireEvent.change(screen.getByLabelText("Files to attach"), { target: { files: [new File(["x"], "cat.gif", { type: "image/gif" })] } })
    const letSavesGo = holdSaves()
    const stream = await sendMessage("Look")
    expect(chatRequests[0].img_paths).toEqual(["attachment/chat/chat-1/cat.gif"])
    const continued = [...savedMessages, ...turn("Asked on the desktop", "Answered there.")]
    storeMessages(continued)
    letSavesGo()
    finishReply(stream, "A cat.")
    await expectShown([...continued, ...turn("Look", "A cat.")])
    expect(storedMessages.at(-2)?.attachments).toMatchObject([{ name: "cat.gif", active: false }])

    const nextStream = await sendMessage("And now?")
    expect(chatRequests[1].img_paths).toEqual([])
    await endWithSave(nextStream)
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
    await endWithSave(chatStreams[0])
  })

  it("says that a save failed and keeps the exchange on screen", async () => {
    isSaveFailing = true
    const stream = await openChatAndSend("And three plus three?")
    stream.emit("token", "Six.")
    stream.emit("done", "")
    stream.end()

    await waitFor(() => expect(historySaves).toHaveLength(2))
    expect(await screen.findByText(/could not be saved.*disk full/)).toBeInTheDocument()
    expect(screen.getByText("And three plus three?")).toBeInTheDocument()
    expect(screen.getByText("Six.")).toBeInTheDocument()
  })

  it("adds its turn after those another device stored, shows them all, and saves the next turn without a conflict", async () => {
    const letSavesGo = holdSaves()
    const stream = await openChatAndSend("And three plus three?")
    const continued = [...savedMessages, ...turn("Asked on the desktop", "Answered there.")]
    storeMessages(continued)
    letSavesGo()
    finishReply(stream, "Six.")

    const bothTurns = [...continued, ...turn("And three plus three?", "Six.")]
    await expectShown(bothTurns)
    await waitFor(() => expect(storedMessages).toEqual(bothTurns))

    const savesBefore = historySaves.length
    finishReply(await sendMessage("And four plus four?"), "Eight.")
    const allTurns = [...bothTurns, ...turn("And four plus four?", "Eight.")]
    await waitFor(() => expect(storedMessages).toEqual(allTurns))
    expect(historySaves).toHaveLength(savesBefore + 2)
    await expectShown(allTurns)
  })

  it("answers on the turns another device added while the screen stayed open, and shows and saves them", async () => {
    render(<PhoneChat />)
    await screen.findByText("Four.")
    await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
    const continued = [...savedMessages, ...turn("Asked on the desktop", "Answered there.")]
    storeMessages(continued)

    const stream = await sendMessage("And three plus three?")
    expect(chatRequests[0].messages).toEqual(continued)
    await expectShown([...continued, ...turn("And three plus three?", "")])

    finishReply(stream, "Six.")
    const allTurns = [...continued, ...turn("And three plus three?", "Six.")]
    await waitFor(() => expect(storedMessages).toEqual(allTurns))
    await expectShown(allTurns)
  })

  it("shows the turns another device adds while the screen stays open, those added during a reply after it", async () => {
    render(<PhoneChat />)
    await screen.findByText("Four.")
    await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
    const continued = [...savedMessages, ...turn("Asked on the desktop", "Answered there.")]
    storeMessages(continued)
    act(() => announceChatWrite(HISTORY_FILE))
    await expectShown(continued)

    const stream = await sendMessage("And three plus three?")
    await waitFor(() => expect(storedMessages).toHaveLength(continued.length + 2))
    storeMessages([...storedMessages, ...turn("Asked there again", "Answered again.")])
    act(() => announceChatWrite(HISTORY_FILE))
    finishReply(stream, "Six.")

    const allTurns = [...continued, ...turn("And three plus three?", "Six."), ...turn("Asked there again", "Answered again.")]
    await expectShown(allTurns)
    await waitFor(() => expect(storedMessages).toEqual(allTurns))
  })

  it("sends nothing and keeps the draft when the chat cannot be read", async () => {
    render(<PhoneChat />)
    await screen.findByText("Four.")
    await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
    isReadFailing = true
    fireEvent.change(screen.getByRole("textbox", { name: "Message" }), { target: { value: "And three plus three?" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    expect(await screen.findByText(/disk gone/)).toBeInTheDocument()
    expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("And three plus three?")
    expect(chatRequests).toHaveLength(0)
  })

  it("does not send a turn twice whose save was stored although its answer was lost", async () => {
    isSaveFailing = true
    finishReply(await openChatAndSend("And three plus three?"), "Six.")
    await screen.findByText(/could not be saved/)
    isSaveFailing = false
    const landed = [...savedMessages, ...turn("And three plus three?", "Six.")]
    storeMessages(landed)

    const stream = await sendMessage("And four plus four?")
    expect(chatRequests[1].messages).toEqual(landed)
    await endWithSave(stream)
  })

  it("keeps a reply streaming behind the other device's turns when the save before it answers", async () => {
    const save = Promise.withResolvers<void>()
    saveGate = save.promise
    const firstStream = await openChatAndSend("And three plus three?")
    const continued = [...savedMessages, ...turn("Asked on the desktop", "Answered there.")]
    storeMessages(continued)
    finishReply(firstStream, "Six.")
    await waitFor(() => expect(historySaves).toHaveLength(1))

    const secondStream = await sendMessage("And four plus four?")
    secondStream.emit("token", "Eig")
    await screen.findByText("Eig")
    save.resolve()
    const firstSaved = [...continued, ...turn("And three plus three?", "Six.")]
    await expectShown([...firstSaved, ...turn("And four plus four?", "Eig")])

    finishReply(secondStream, "ht.")
    const allTurns = [...firstSaved, ...turn("And four plus four?", "Eight.")]
    await waitFor(() => expect(storedMessages).toEqual(allTurns))
    await expectShown(allTurns)
  })

  it("keeps the other device's turns when a save already waits behind the one that brings them", async () => {
    const save = Promise.withResolvers<void>()
    saveGate = save.promise
    const firstStream = await openChatAndSend("And three plus three?")
    const continued = [...savedMessages, ...turn("Asked on the desktop", "Answered there.")]
    storeMessages(continued)
    finishReply(firstStream, "Six.")
    await waitFor(() => expect(historySaves).toHaveLength(1))

    finishReply(await sendMessage("And four plus four?"), "Eight.")
    await screen.findByText("Eight.")
    // The reply's end queues its save in the same step that takes Stop away
    await waitFor(() => expect(screen.queryByRole("button", { name: "Stop" })).toBeNull())
    expect(historySaves).toHaveLength(1)
    save.resolve()

    const allTurns = [...continued, ...turn("And three plus three?", "Six."), ...turn("And four plus four?", "Eight.")]
    await waitFor(() => expect(storedMessages).toEqual(allTurns))
    await expectShown(allTurns)
  })

  it("answers on a turn whose save landed while the chat was read again", async () => {
    // A failed first save leaves its notice, which the answer to the next save takes away
    const failedSave = Promise.withResolvers<void>()
    saveGate = failedSave.promise
    isSaveFailing = true
    finishReply(await openChatAndSend("And three plus three?"), "Six.")
    await waitFor(() => expect(historySaves).toHaveLength(1))
    finishReply(await sendMessage("And four plus four?"), "Eight.")
    await screen.findByText("Eight.")
    const nextSave = Promise.withResolvers<void>()
    saveGate = nextSave.promise
    failedSave.resolve()
    await screen.findByText(/could not be saved/)
    await waitFor(() => expect(historySaves).toHaveLength(2))
    isSaveFailing = false

    const read = Promise.withResolvers<void>()
    nextReadGate = read.promise
    const thirdStream = sendMessage("And five plus five?")
    await waitFor(() => expect(nextReadGate).toBeNull())
    nextSave.resolve()
    await waitFor(() => expect(screen.queryByText(/could not be saved/)).toBeNull())
    read.resolve()

    await endWithSave(await thirdStream)
    expect(chatRequests[2]).toMatchObject({
      messages: [...savedMessages, ...turn("And three plus three?", "Six."), ...turn("And four plus four?", "Eight.")],
    })
  })

  it("refuses a second send while the first is being prepared or answered", async () => {
    const { result } = renderHook(() => useChatSession(HISTORY_FILE))
    await waitFor(() => expect(result.current.chat).not.toBeNull())
    const sendSecond = () => result.current.send("Two", "openai/gpt")

    const read = Promise.withResolvers<void>()
    nextReadGate = read.promise
    let first = Promise.resolve()
    act(() => { first = result.current.send("One", "openai/gpt") })
    await expect(sendSecond()).rejects.toThrow()

    await act(async () => {
      read.resolve()
      await first
    })
    await waitFor(() => expect(chatStreams).toHaveLength(1))
    await expect(sendSecond()).rejects.toThrow()
    expect(chatStreams).toHaveLength(1)
    await act(() => endWithSave(chatStreams[0]))
  })

  it("saves a turn whose save failed together with the next one", async () => {
    isSaveFailing = true
    finishReply(await openChatAndSend("And three plus three?"), "Six.")
    await screen.findByText(/could not be saved/)

    isSaveFailing = false
    finishReply(await sendMessage("And four plus four?"), "Eight.")
    await waitFor(() => expect(storedMessages).toEqual([
      ...savedMessages, ...turn("And three plus three?", "Six."), ...turn("And four plus four?", "Eight."),
    ]))
    expect(screen.queryByText(/could not be saved/)).toBeNull()
  })

  it("shows the drafts of a saved reply's plot without opening their lines", async () => {
    const detail = { title: "Sine", script: "fig", draft: 2, imageAsset: "sandbox/assets/png" }
    storedMessages = [savedMessages[0], { role: "assistant", content: "Four.", tool_calls: [{ id: "p", name: "show_plot", arguments: {}, status: "done", detail }] }]
    render(<PhoneChat />)

    expect(await screen.findByRole("img", { name: "Sine, draft 2" })).toBeInTheDocument()
  })

  it("shows a saved reply's reasoning in a reasoning block and only the answer as text", async () => {
    storedMessages = [savedMessages[0], { role: "assistant", content: "<thought>\nTwo pairs.\n</thought>\n\nFour." }]
    render(<PhoneChat />)

    expect(await screen.findByText("Four.")).toBeInTheDocument()
    expect(screen.getByRole("list", { name: "Chat" })).not.toHaveTextContent(/thought|Two pairs/)
    fireEvent.click(screen.getByRole("button", { name: "Thinking" }))
    expect(await screen.findByText("Two pairs.")).toBeInTheDocument()
  })

  it("shows a streaming reply's reasoning in a reasoning block and only the answer as text", async () => {
    const stream = await openChatAndSend("And three plus three?")
    const conversation = screen.getByRole("list", { name: "Chat" })

    stream.emit("token", "<thought>\nTwo triples.")
    fireEvent.click(await screen.findByRole("button", { name: "Thinking" }))
    expect(await screen.findByText("Two triples.")).toBeInTheDocument()
    expect(conversation).not.toHaveTextContent(/thought/)

    stream.emit("token", "\n</thought>\n\nSix.")
    expect(await screen.findByText("Six.")).toBeInTheDocument()
    expect(screen.getByText("Two triples.")).toBeInTheDocument()
    expect(conversation).not.toHaveTextContent(/thought/)
  })
})
