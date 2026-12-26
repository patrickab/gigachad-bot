import { act, renderHook } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { useOutgoing, useRefusedOutgoing } from "../useOutgoing"

const setup = () => renderHook((props: { isOpen: boolean; failure: string | null }) => useOutgoing({ ...props, open: vi.fn() }), { initialProps: { isOpen: true, failure: null as string | null } })
type View = ReturnType<typeof setup>
const submit = (view: View) => {
  let sent!: Promise<boolean>
  act(() => { sent = view.result.current.submit("text") })
  return sent
}

it.each<[string, (view: View) => void]>([
  ["the document goes away", (view) => view.unmount()],
  ["the chat is closed", (view) => view.rerender({ isOpen: false, failure: null })],
])("gives an unsent message back when %s", async (_case, end) => {
  const view = setup()
  const sent = submit(view)
  act(() => end(view))
  await expect(sent).resolves.toBe(false)
})

it("gives an unsent message back with the reason when the chat fails to open", async () => {
  const view = setup()
  const sent = submit(view)
  act(() => view.rerender({ isOpen: true, failure: "The engine is down" }))
  await expect(sent).rejects.toThrow("The engine is down")
})

it("leaves a message to the view that already sends it", async () => {
  const view = setup()
  const sent = submit(view)
  const { claim, onSettled } = view.result.current.outgoing!
  expect(claim()).toBe(true)
  view.unmount()
  act(() => onSettled(true))
  await expect(sent).resolves.toBe(true)
})

it("a chat that failed refuses the message waiting for it", async () => {
  const view = setup()
  const sent = submit(view)
  act(() => { renderHook(() => useRefusedOutgoing(view.result.current.outgoing, true)) })
  await expect(sent).resolves.toBe(false)
})
