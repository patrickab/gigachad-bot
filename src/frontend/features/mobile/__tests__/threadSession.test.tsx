// One agent session on the phone: its conversation, sending, stopping, the model choice and the reconnect of its live events.
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react"
import type { ComponentProps } from "react"
import { beforeAll, beforeEach, describe, expect, it } from "vitest"
import { latestSocket } from "@/__tests__/fakeSocket"
import {
  addThread, backend, engineEvent, installFakeThreadBackend, PI_HARNESS, resetFakeThreadBackend, socket,
} from "@/__tests__/threadBackend"
import { assistantItem, AT, userItem } from "@/__tests__/threadFixtures"
import { runThreadShell } from "@/lib/client"
import { startPageRecording } from "@/lib/perf"
import { takeRecords } from "@/lib/perf/records"
import type { Harness, TakenBackMessage, TranscriptItem } from "@/lib/domain/threads"
import { useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import { ThreadConversation } from "../thread/ThreadConversation"
import { startSessionOpening } from "../ui"

const RECONNECT_WAIT_MS = 5_000
const PHONE_WIDTH_PX = 390
const PHONE_HEIGHT_PX = 844

const HARNESS: Harness = {
  ...PI_HARNESS,
  models: [...PI_HARNESS.models, { id: "openai/gpt", label: "GPT", thinkingLevels: [], contextWindow: null }],
}

const transcript: TranscriptItem[] = [
  userItem("u1", "t1", "List the folder"),
  { id: "call-1", turn: "t1", at: AT, type: "tool_call", callId: "call-1", name: "bash", input: { command: "ls -la" } },
  { id: "result-1", turn: "t1", at: AT, type: "tool_result", callId: "call-1", output: "README.md", isError: false },
  assistantItem("a1", "t1", "The folder holds a readme."),
]

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

function answerStop(...returned: TakenBackMessage[]) {
  backend.answers.set("POST /interrupt", () => jsonResponse({ returned, failure: null }))
}

/** The writes the backend received, in order; `route` is the path below the thread. */
function writes() {
  const requests = backend.requests.filter((request) => request.method !== "GET")
  return requests.map(({ method, path, body }) => ({ method, route: path.replace(/^\/threads\/[^/]+/, ""), body }))
}

async function openThread(threadId: string, onShell?: ComponentProps<typeof ThreadConversation>["onShell"]) {
  addThread(threadId, { items: transcript })
  render(<ThreadConversation threadId={threadId} onShell={onShell} />)
  socket()
  await screen.findByText("The folder holds a readme.")
}

function typeAndSend(text: string) {
  fireEvent.change(screen.getByRole("textbox", { name: "Message" }), { target: { value: text } })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
}

function sends() {
  return writes().filter((write) => write.route === "/send").map((write) => write.body as { text: string; mode: string })
}

beforeAll(() => {
  installFakeThreadBackend()
  backend.harnesses = [HARNESS]
  Object.defineProperty(window, "innerWidth", { configurable: true, value: PHONE_WIDTH_PX })
  Object.defineProperty(window, "innerHeight", { configurable: true, value: PHONE_HEIGHT_PX })
  window.dispatchEvent(new Event("resize"))
})

beforeEach(() => {
  resetFakeThreadBackend()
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

  it("shows why the secret requests could not be read, although none is listed", async () => {
    backend.answers.set("GET /secrets", () => jsonResponse({ detail: "Secret store is down" }, 500))

    await openThread("unreadable-secrets")

    expect(await screen.findByRole("alert")).toHaveTextContent("Secret store is down")
  })

  it("sends a prompt while idle and steers into a running turn", async () => {
    await openThread("steering")
    typeAndSend("Count the files")
    await waitFor(() => expect(sends()).toMatchObject([{ text: "Count the files", images: [], mode: "prompt" }]))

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

  it("keeps a prompt on its way in one place for a reload, not in the draft too", async () => {
    const { promise: sendAnswer, resolve: answer } = Promise.withResolvers<Response>()
    backend.answers.set("POST /send", () => sendAnswer)
    await openThread("stored-once")
    typeAndSend("Count the files")
    await waitFor(() => expect(sends()).toHaveLength(1))
    const storedTexts = Array.from({ length: localStorage.length }, (_, index) => localStorage.getItem(localStorage.key(index)!)!)
    expect(storedTexts.filter((text) => text.includes("Count the files"))).toHaveLength(1)
    await act(async () => answer(new Response(null, { status: 204 })))
  })

  it.each([
    { outcome: "succeeds", status: 204, draft: "Second thought" },
    { outcome: "is refused", status: 409, draft: "First thought\n\nSecond thought" },
  ])("keeps text typed while a send is pending when the send $outcome", async ({ outcome, status, draft }) => {
    const { promise: sendAnswer, resolve: answer } = Promise.withResolvers<Response>()
    backend.answers.set("POST /send", () => sendAnswer)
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
    socket().emit("following", { type: "pending.updated", pending: [{ id: "p1", delivery: "queue", text: "Then summarize", at: AT }] })
    expect(await screen.findByRole("region", { name: "Follow-ups" })).toHaveTextContent("Then summarize")

    socket().emit("following", { type: "pending.updated", pending: [] })
    await waitFor(() => expect(screen.queryByRole("region", { name: "Follow-ups" })).toBeNull())
  })

  it("shows an error notice arriving on the open thread", async () => {
    await openThread("noticing")
    const text = "The queued message \"Then summarize\" could not start: no model"

    socket().emit("noticing", {
      type: "item.added",
      item: { id: "n1", turn: "t2", at: AT, type: "notice", origin: { kind: "harness" }, level: "error", text },
    })

    expect(await screen.findByRole("alert")).toHaveTextContent(text)
  })

  it.each([
    { text: "!git status", route: "/shell", body: { command: "git status", context: true } },
    { text: "!!git status", route: "/shell", body: { command: "git status", context: false } },
    { text: "/compact keep the plan", route: "/command", body: { name: "compact", args: "keep the plan" } },
  ])("runs $text instead of sending it", async ({ text, route, body }) => {
    const threadId = `typed-${text}`
    const runShell = (command: string, context: boolean) => runThreadShell(threadId, command, context).then(() => {})
    await openThread(threadId, runShell)

    typeAndSend(text)

    await waitFor(() => expect(writes()).toEqual([expect.objectContaining({ route, body })]))
    expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("")
  })

  it("compacts for a follow-up only once the running turn ended", async () => {
    await openThread("compacting")
    socket().emit("compacting", { type: "turn.started", turn: "t2" })
    fireEvent.click(await screen.findByRole("radio", { name: "Follow up" }))
    typeAndSend("/compact")
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue(""))
    expect(writes()).toEqual([])

    socket().emit("compacting", { type: "turn.ended", turn: "t2", result: { status: "completed", usage: null } })

    await waitFor(() => expect(writes()).toEqual([expect.objectContaining({ route: "/command", body: { name: "compact", args: "" } })]))
  })

  it("keeps a shell command in the draft where the chat has no shell", async () => {
    await openThread("shell-less")

    typeAndSend("!git status")

    expect(await screen.findByRole("alert")).toHaveTextContent("Shell commands (!) are not available in this chat")
    expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("!git status")
    expect(writes()).toEqual([])
  })

  it("runs the command of a notice's button", async () => {
    await openThread("notice-action")
    socket().emit("notice-action", {
      type: "item.added",
      item: {
        id: "n1", turn: "t2", at: AT, type: "notice", origin: { kind: "harness" }, level: "warning", text: "Context almost full",
        action: { label: "Compact", kind: "command", name: "compact", args: "keep code" },
      },
    })

    fireEvent.click(await screen.findByRole("button", { name: "Compact" }))

    await waitFor(() => expect(writes()).toEqual([expect.objectContaining({ route: "/command", body: { name: "compact", args: "keep code" } })]))
  })

  it("interrupts the turn and puts waiting messages back into the draft, also one not listed yet", async () => {
    answerStop({ text: "Afterwards, commit", images: [] })
    await openThread("stopping")
    socket().emit("stopping", { type: "turn.started", turn: "t2" })

    fireEvent.click(await screen.findByRole("button", { name: "Stop" }))

    await waitFor(() => expect(writes().map((write) => write.route)).toEqual(["/interrupt"]))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("Afterwards, commit"))
  })

  it.each([
    { stop: "without an answer", threadId: "stopping-unanswered", answer: () => { throw new TypeError("Failed to fetch") } },
    { stop: "on an older backend, which answers nothing,", threadId: "stopping-older", answer: () => new Response(null, { status: 204 }) },
  ])("puts back only the message a stop $stop dropped, once the thread is read again", async ({ threadId, answer }) => {
    await openThread(threadId)
    const [dropped, kept] = ["Drop me", "Keep me"].map((text, index) => ({ id: `p${index}`, delivery: "queue" as const, text, at: AT }))
    socket().emit(threadId, { type: "turn.started", turn: "t2" })
    socket().emit(threadId, { type: "pending.updated", pending: [dropped, kept] })
    backend.answers.set("POST /interrupt", () => {
      backend.threads.get(threadId)!.pending = [kept]
      return answer()
    })

    fireEvent.click(await screen.findByRole("button", { name: "Stop" }))

    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("Drop me"))
    expect(screen.getByRole("alert")).toHaveTextContent("images they had were not restored")
  })

  it("shows no error for a stop an older backend answers with nothing", async () => {
    backend.answers.set("POST /interrupt", () => new Response(null, { status: 204 }))
    await openThread("stopping-older-empty")
    socket().emit("stopping-older-empty", { type: "turn.started", turn: "t2" })

    fireEvent.click(await screen.findByRole("button", { name: "Stop" }))

    await waitFor(() => expect(writes().map((write) => write.route)).toEqual(["/interrupt"]))
    await act(async () => {})
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("shows a waiting skill message as the call the user typed, also back in the draft", async () => {
    const sent = '<skill name="review" location="/skills/review/SKILL.md">\nReferences are relative to /skills/review.\n\nRead it all.\n</skill>\n\nthe diff'
    answerStop({ text: sent, images: [] })
    await openThread("waiting-skill")
    socket().emit("waiting-skill", { type: "turn.started", turn: "t2" })
    socket().emit("waiting-skill", { type: "pending.updated", pending: [{ id: "p1", delivery: "queue", text: sent, at: AT }] })
    expect(await screen.findByText("$review the diff")).toBeInTheDocument()

    fireEvent.click(await screen.findByRole("button", { name: "Stop" }))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("$review the diff"))
  })

  it("puts the images of a waiting message back into the draft with its text", async () => {
    answerStop({ text: "Look at this", images: [{ mimeType: "image/png", data: "AQID" }] })
    await openThread("stopping-images")
    socket().emit("stopping-images", { type: "turn.started", turn: "t2" })
    fireEvent.click(await screen.findByRole("button", { name: "Stop" }))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("Look at this"))
    expect(within(screen.getByRole("list", { name: "Attached files" })).getAllByRole("listitem")).toHaveLength(1)
  })

  it("puts a held message back into the draft on Stop, its images included", async () => {
    await openThread("stopping-held")
    socket().emit("stopping-held", { type: "turn.started", turn: "t2" })
    const stop = await screen.findByRole("button", { name: "Stop" })
    const { result: followUps } = renderHook(() => useThreadFollowUps("stopping-held"))
    backend.answers.set("POST /send", () => jsonResponse({ detail: { code: "engine_outdated", message: "The engine must be updated first" } }, 503))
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

    await waitFor(() => expect(writes()).toEqual([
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
    socket().emit("recorded", { type: "item.added", item: userItem("u2", "t2", "And now?") })
    await expectRecorded("send.own_message")
    expect(recorded).not.toContain("send.first_output")

    socket().emit("recorded", { type: "item.added", item: assistantItem("a2", "t2", "Now it is done.") })
    await expectRecorded("send.first_output")
  })

  it("shows the thread reconnecting after a dropped socket, then every event once after the reopen", async () => {
    const toolCall = (name: string) => engineEvent("resuming", {
      type: "item.added", item: { id: name, turn: "t2", at: AT, type: "tool_call", callId: name, name, input: {} },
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

    await waitFor(() => expect(latestSocket()).not.toBe(droppedSocket), { timeout: RECONNECT_WAIT_MS })
    const reopenedSocket = socket()
    await waitFor(() => expect(reopenedSocket.subscriptionsOf("resuming")).toEqual([{ type: "subscribe", threadId: "resuming", cursor: lastSeen.cursor }]))
    reopenedSocket.deliver([lastSeen, ...missed])

    fireEvent.click(await screen.findByRole("button", { name: /4 steps/, expanded: false }))
    for (const name of ["event-1", "event-2", "event-3", "event-4"]) expect(screen.getAllByRole("button", { name: new RegExp(`^(Running )?${name}$`) })).toHaveLength(1)
    await waitFor(() => expect(screen.queryByRole("status", { name: "Thread connection" })).toBeNull())
  }, RECONNECT_WAIT_MS * 2)
})
