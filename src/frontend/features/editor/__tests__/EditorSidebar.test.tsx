// The inline edit panel's end: a completed reply can be applied, a failed one shows its error and cannot.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import type { SSEEvent } from "@/lib/client"
import { InlineEditPanel } from "../EditorSidebar"

const { createChatStream } = vi.hoisted(() => ({ createChatStream: vi.fn() }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/client")>()), createChatStream }))

const token = (data: string): SSEEvent => ({ event: "token", data })
const DONE: SSEEvent = { event: "done", data: "" }
const ERROR_EVENT: SSEEvent = { event: "error", data: "model gone" }

/** Ask the panel for an edit; the reply is `events`, then `connectionError` when given. */
async function askForEdit(events: SSEEvent[], connectionError?: Error) {
  async function* reply() {
    yield* events
    if (connectionError) throw connectionError
  }
  // Every attempt answers alike: a connection that died before the first event is dialled again
  createChatStream.mockImplementation(() => Object.assign(reply(), { abort: () => {} }))
  const onApply = vi.fn()
  const { container } = render(<InlineEditPanel selectedText="old" model="model" onApply={onApply} onClose={() => {}} />)
  const input = screen.getByPlaceholderText("Describe the edit…")
  fireEvent.change(input, { target: { value: "shorten" } })
  await act(async () => { fireEvent.keyDown(input, { key: "Enter" }) })
  return { container, onApply }
}

afterEach(cleanup)

it.each([
  { failure: "an error event at once", events: [ERROR_EVENT], connectionError: undefined, arrived: "" },
  { failure: "an error event after partial text", events: [token("half a text"), ERROR_EVENT], connectionError: undefined, arrived: "half a text" },
  { failure: "a dropped connection at once", events: [], connectionError: new TypeError("model gone"), arrived: "" },
  { failure: "a dropped connection after partial text", events: [token("half a text")], connectionError: new TypeError("model gone"), arrived: "half a text" },
])("shows $failure and offers no Apply", async ({ events, connectionError, arrived }) => {
  const { container } = await askForEdit(events, connectionError)
  expect((await screen.findByRole("alert")).textContent).toContain("model gone")
  await waitFor(() => expect(container.textContent).toContain(arrived))
  expect(screen.queryByRole("button", { name: "Stop assistant" })).toBeNull()
  expect(screen.queryByRole("button", { name: "Apply" })).toBeNull()
})

it("applies a completed reply", async () => {
  const { onApply } = await askForEdit([token("new"), DONE])
  fireEvent.click(await screen.findByRole("button", { name: "Apply" }))
  expect(onApply).toHaveBeenCalledWith("new")
  expect(screen.queryByRole("alert")).toBeNull()
})
