import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import type { PendingMessage } from "@/lib/client"
import { PendingMessages } from "../PendingMessages"

const fake = vi.hoisted(() => ({ pending: [] as unknown[], takeBack: vi.fn(), steerNow: vi.fn() }))
vi.mock("../useThread", () => ({
  useThreadSelector: (_threadId: string, select: (state: unknown) => unknown) => select({ thread: { pending: fake.pending } }),
  useThreadActions: () => ({ takeBack: fake.takeBack, steerNow: fake.steerNow }),
}))

const at = "2026-01-01T00:00:00Z"

beforeEach(() => {
  vi.clearAllMocks()
  fake.pending = [
    { id: "s1", delivery: "steer", text: "use bun", at }, { id: "q1", delivery: "queue", text: "then commit", at },
  ] satisfies PendingMessage[]
})

const button = (region: string, name: RegExp) => within(screen.getByRole("region", { name: region })).getByRole("button", { name })

it("hands a message taken off the queue to the composer, and drops a removed one", async () => {
  const taken = { text: "use bun", images: [] }
  fake.takeBack.mockResolvedValue(taken)
  const onEdit = vi.fn()
  render(<PendingMessages threadId="t1" onEdit={onEdit} />)

  fireEvent.click(button("Steering", /Edit/))
  await waitFor(() => expect(onEdit).toHaveBeenCalledWith(taken))
  fireEvent.click(button("Follow-ups", /Remove/))
  await waitFor(() => expect(fake.takeBack).toHaveBeenLastCalledWith("q1"))
  expect(onEdit).toHaveBeenCalledTimes(1)
})

it("sends a follow-up into the running turn, a steer offers no such button", async () => {
  fake.steerNow.mockResolvedValue(true)
  render(<PendingMessages threadId="t1" onEdit={() => {}} />)

  fireEvent.click(button("Follow-ups", /Send now/))
  await waitFor(() => expect(fake.steerNow).toHaveBeenCalledWith("q1"))
  expect(screen.getAllByRole("button", { name: /Send now/ })).toHaveLength(1)
})

it("says so for a while when the agent was faster", async () => {
  fake.takeBack.mockResolvedValue(null)
  const onEdit = vi.fn()
  render(<PendingMessages threadId="t1" onEdit={onEdit} />)

  fireEvent.click(button("Steering", /Edit/))

  expect(await screen.findByRole("status")).toHaveTextContent("already taken")
  expect(onEdit).not.toHaveBeenCalled()
  await waitFor(() => expect(screen.queryByRole("status")).toBeNull(), { timeout: 8_000 })
}, 10_000)
