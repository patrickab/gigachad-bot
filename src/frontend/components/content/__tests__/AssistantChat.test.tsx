// The assistant chat's replies: formatted while they arrive, finished text and actions at the end, a failure named.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { SSEEvent } from "@/lib/client"
import { AssistantChat, useAssistantChat } from "../AssistantChat"

const { createChatStream } = vi.hoisted(() => ({ createChatStream: vi.fn() }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/client")>()), createChatStream }))

/** The next reply, fed by the test. */
function fakeReply() {
  let controller!: ReadableStreamDefaultController<SSEEvent>
  const events = new ReadableStream<SSEEvent>({ start: (started) => { controller = started } })
  createChatStream.mockReturnValueOnce(Object.assign(events, { abort: () => {} }))
  return {
    token: (data: string) => controller.enqueue({ event: "token", data }),
    done: () => controller.enqueue({ event: "done", data: "" }),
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

it("shows the text that arrived and the error of a failed reply", async () => {
  const { container } = render(<Chat />)
  const reply = fakeReply()
  ask()
  await act(async () => reply.token("half an answer"))
  await act(async () => reply.fail("model gone"))
  await waitFor(() => expect(container.textContent).toContain("model gone"))
  expect(container.textContent).toContain("half an answer")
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
