// Tests of what stands in the place of a factory agent's transcript, read through `useTaskSession` with the session route stubbed.
import { act, cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { NOTICE_REST_MS, type LegacySessionItems, type ThreadItem } from "@/lib/client"
import { sendNotice, stubNoticeSocket } from "@/__tests__/fakeNoticeSocket"

const api = vi.hoisted(() => ({ fetchLegacySessionItems: vi.fn<() => Promise<LegacySessionItems>>() }))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...(await importOriginal<object>()), ...api }))

import { TaskSession } from "../TaskSession"
import { useTaskSession } from "../useTaskSession"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

const NO_FILE = "The messages of this session are not on this machine."
const NO_MESSAGES = "No messages in this session so far"
const LOG_ENTRY: ThreadItem = { kind: "harness", itemId: "h1", harness: "pi", type: "entry/factory-round", payload: { data: null } }
const PROMPT: ThreadItem = { kind: "user", itemId: "u1", text: "Fix the header", images: [], contextLabels: [] }

function SessionOfAgent() {
  return <TaskSession session={useTaskSession("s1", true)} />
}

async function renderSession() {
  render(<SessionOfAgent />)
  await act(() => vi.advanceTimersByTimeAsync(0))
}

/** News of the session, once the read before it has rested. */
async function readAgain() {
  await act(() => vi.advanceTimersByTimeAsync(NOTICE_REST_MS))
  await act(async () => {
    sendNotice(["session:s1"])
    await vi.advanceTimersByTimeAsync(NOTICE_REST_MS)
  })
}

beforeEach(() => {
  vi.useFakeTimers()
  stubNoticeSocket()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  api.fetchLegacySessionItems.mockReset()
})

it("shows why the first read failed instead of the loading line, until a read works", async () => {
  api.fetchLegacySessionItems.mockRejectedValue(new Error(NO_FILE))
  await renderSession()
  expect(screen.getAllByText(NO_FILE)).toHaveLength(1)
  expect(screen.queryByText("Loading session")).toBeNull()

  api.fetchLegacySessionItems.mockResolvedValue({ items: [PROMPT], complete: true })
  await readAgain()
  expect(screen.getByText("Fix the header")).toBeTruthy()
  expect(screen.queryByText(NO_FILE)).toBeNull()
})

it.each([
  { name: "factory log entries alone", items: [LOG_ENTRY] },
  { name: "no items", items: [] },
])("says that a session with $name has no messages", async ({ items }) => {
  api.fetchLegacySessionItems.mockResolvedValue({ items, complete: true })
  await renderSession()
  expect(screen.getByText(NO_MESSAGES)).toBeTruthy()
})

it("keeps a held transcript when a later read fails, with the error beside it", async () => {
  api.fetchLegacySessionItems.mockResolvedValue({ items: [LOG_ENTRY, PROMPT], complete: true })
  await renderSession()
  api.fetchLegacySessionItems.mockRejectedValue(new Error(NO_FILE))
  await readAgain()
  expect(screen.getByText("Fix the header")).toBeTruthy()
  expect(screen.getAllByText(NO_FILE)).toHaveLength(1)
  expect(screen.queryByText(NO_MESSAGES)).toBeNull()
})
