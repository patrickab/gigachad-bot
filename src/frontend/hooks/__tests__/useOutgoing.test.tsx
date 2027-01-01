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

it.each([true, false])("leaves a message to the view that already sends it, settled with %s", async (isSent) => {
  const view = setup()
  const sent = submit(view)
  const { take } = view.result.current.outgoing!
  const message = take()!
  expect(message.text).toBe("text")
  expect(take()).toBeNull()
  view.unmount()
  act(() => message.settle(isSent))
  await expect(sent).resolves.toBe(isSent)
})

it("a chat that failed refuses the message waiting for it", async () => {
  const view = setup()
  const sent = submit(view)
  act(() => { renderHook(() => useRefusedOutgoing(view.result.current.outgoing, true)) })
  await expect(sent).resolves.toBe(false)
})

it.each([
  { case: "comes", isShown: true },
  { case: "is refused its place", isShown: false },
])("keeps a message while its chat is on its way, which then $case", async ({ isShown }) => {
  const opening = Promise.withResolvers<boolean>()
  const view = renderHook(({ isOpen }) => useOutgoing({ isOpen, open: () => opening.promise }), { initialProps: { isOpen: false } })
  let sent!: Promise<boolean>
  act(() => { sent = view.result.current.submit("text") })
  expect(view.result.current.outgoing).not.toBeNull()
  await act(async () => {
    opening.resolve(isShown)
    if (isShown) view.rerender({ isOpen: true })
  })
  if (isShown) act(() => view.result.current.outgoing!.take()!.settle(true))
  await expect(sent).resolves.toBe(isShown)
  expect(view.result.current.outgoing).toBeNull()
})
