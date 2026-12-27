// The assistant chat's replies: formatted while they arrive, finished text and actions at the end, a failure named.
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { SSEEvent } from "@/lib/client"
import { AssistantChat, useAssistantChat, useOneShotStream } from "../AssistantChat"

const { createChatStream } = vi.hoisted(() => ({ createChatStream: vi.fn() }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/client")>()), createChatStream }))

/** The next reply, fed by the test. */
function fakeReply() {
  let controller!: ReadableStreamDefaultController<SSEEvent>
  const events = new ReadableStream<SSEEvent>({ start: (started) => { controller = started } })
  // A browser's abort is an `Error`, jsdom's DOMException is not
  const abort = () => controller.error(Object.assign(new Error("Aborted"), { name: "AbortError" }))
  createChatStream.mockReturnValueOnce(Object.assign(events, { abort }))
  return {
    abort,
    token: (data: string) => controller.enqueue({ event: "token", data }),
    done: () => controller.enqueue({ event: "done", data: "" }),
    errorEvent: (message: string) => controller.enqueue({ event: "error", data: message }),
    close: () => controller.close(),
    fail: (message: string) => controller.error(new Error(message)),
  }
}

const apply = vi.fn()

function Chat() {
  const chat = useAssistantChat("model", "system")
  return (
    <>
      <button onClick={() => chat.send("question")}>Ask</button>
      <AssistantChat chat={chat} inputLabel="Message" renderActions={(reply) => <button onClick={() => apply(reply)}>Apply</button>} />
    </>
  )
}

const ask = () => fireEvent.click(screen.getByRole("button", { name: "Ask" }))

// jsdom has no element scrolling
beforeEach(() => { Element.prototype.scrollTo = () => {} })
afterEach(() => {
  cleanup()
  Reflect.deleteProperty(Element.prototype, "scrollTo")
  apply.mockReset()
})

it("formats only the reply still arriving as unfinished text, and offers its actions once it ended", async () => {
  const { container } = render(<Chat />)

  const first = fakeReply()
  ask()
  await act(async () => first.token("- energy $E=mc^2$\n- an **unclosed"))
  await waitFor(() => expect(container.querySelector("li .katex")).not.toBeNull())
  // Streamdown closes markers only while a text streams
  await waitFor(() => expect(container.textContent).not.toContain("**unclosed"))
  expect(screen.queryByRole("button", { name: "Apply" })).toBeNull()

  await act(async () => first.done())
  await waitFor(() => expect(container.textContent).toContain("**unclosed"))
  fireEvent.click(screen.getByRole("button", { name: "Apply" }))
  expect(apply).toHaveBeenCalledWith("- energy $E=mc^2$\n- an **unclosed")

  const second = fakeReply()
  ask()
  await act(async () => second.token("a **second"))
  await waitFor(() => expect(container.textContent).toContain("a second"))
  expect(container.textContent).toContain("**unclosed")
})

type FakeReply = ReturnType<typeof fakeReply>

const FAILURES: { failure: string; fail: (reply: FakeReply) => void; shown: string }[] = [
  { failure: "an error event", fail: (reply) => reply.errorEvent("model gone"), shown: "model gone" },
  { failure: "a dropped connection", fail: (reply) => reply.fail("model gone"), shown: "model gone" },
  { failure: "a stream closed early", fail: (reply) => reply.close(), shown: "The connection ended before the reply was complete" },
]
const FAILED_REPLIES = FAILURES.flatMap((failure) => [
  { ...failure, moment: "at once", arrived: "" },
  { ...failure, moment: "after partial text", arrived: "half an answer" },
])

it.each(FAILED_REPLIES)("shows the error of $failure $moment and offers no action on that reply", async ({ fail, shown, arrived }) => {
  const { container } = render(<Chat />)
  const reply = fakeReply()
  ask()
  if (arrived) await act(async () => reply.token(arrived))
  await act(async () => fail(reply))
  await waitFor(() => expect(container.textContent).toContain(shown))
  expect(container.textContent).toContain(arrived)
  expect(screen.queryByRole("button", { name: "Apply" })).toBeNull()

  const next = fakeReply()
  ask()
  await act(async () => next.token("whole answer"))
  await act(async () => next.done())
  fireEvent.click(await screen.findByRole("button", { name: "Apply" }))
  expect(apply).toHaveBeenCalledWith("whole answer")
})

it("shows no error for a reply the user stopped", async () => {
  const { container } = render(<Chat />)
  const reply = fakeReply()
  ask()
  await act(async () => reply.token("half an answer"))
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "Stop generating" })))
  fireEvent.click(await screen.findByRole("button", { name: "Apply" }))
  expect(apply).toHaveBeenCalledWith("half an answer")
  expect(container.textContent).not.toContain("Error:")
})

it.each([
  { appendErrors: true, text: "half\n\n**Error:** model gone", error: null },
  { appendErrors: false, text: "half", error: "model gone" },
])("puts a one-shot reply's error into its text only with appendErrors ($appendErrors)", async ({ appendErrors, text, error }) => {
  const { result } = renderHook(() => useOneShotStream("model", { appendErrors }))
  const reply = fakeReply()
  act(() => { void result.current.ask("question", "system") })
  await act(async () => reply.token("half"))
  await act(async () => reply.errorEvent("model gone"))
  await waitFor(() => expect(result.current.isStreaming).toBe(false))
  expect(result.current).toMatchObject({ text, error })
})

it("keeps a model's reasoning out of the shown reply, of its actions and of the next request", async () => {
  const { container } = render(<Chat />)
  const first = fakeReply()
  ask()
  await act(async () => first.token("<thought>\nsecret plan"))
  await act(async () => first.token("\n</thought>\n\nthe answer"))
  await waitFor(() => expect(container.textContent).toContain("the answer"))
  await act(async () => first.done())
  fireEvent.click(await screen.findByRole("button", { name: "Apply" }))
  expect(container.textContent).not.toContain("secret plan")
  expect(apply).toHaveBeenCalledWith("the answer")

  fakeReply()
  ask()
  // Its replies go into the document as they are, so it never asks for diagrams
  expect(createChatStream.mock.lastCall?.[0]).not.toHaveProperty("draws_diagrams")
  expect(createChatStream.mock.lastCall?.[0].messages).toEqual([
    { role: "user", content: "question" }, { role: "assistant", content: "the answer" },
  ])
})

it("shows the error of a reply that failed while the model was still reasoning", async () => {
  const { container } = render(<Chat />)
  const reply = fakeReply()
  ask()
  await act(async () => reply.token("<thought>\nsecret plan"))
  await act(async () => reply.fail("model gone"))
  await waitFor(() => expect(container.textContent).toContain("model gone"))
  expect(container.textContent).not.toContain("secret plan")
})
