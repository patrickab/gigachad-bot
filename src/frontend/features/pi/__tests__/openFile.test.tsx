import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { TranscriptItem } from "@/lib/domain/threads"
import { liveThread } from "@/lib/client"
import { ThreadView } from "../ThreadView"
import { backend, installFakeThreadBackend, resetFakeThreadBackend, socket, threadSummary, userItem } from "./fakeThreadBackend"

/** Pi's `/files` pick (`pi-extensions/files.ts`) reaching a thread view as a `pi.custom/open-file` item (faked backend). */

const openFile = vi.hoisted(() => vi.fn())
vi.mock("@/features/editor/FilePanel", () => ({ useOpenFile: () => openFile }))
vi.mock("@/hooks/useResource", async (importOriginal) => ({
  useResourceOnMount: (await importOriginal<typeof import("@/hooks/useResource")>()).useResourceOnMount,
  useResource: () => undefined,
  useResourceState: () => ({ value: undefined, error: null }),
  useResourceFamily: () => ({}),
}))
vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))

beforeAll(() => { Element.prototype.scrollIntoView = () => {} })
vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
const stored = new Map<string, string>()
vi.stubGlobal("localStorage", {
  getItem: (key: string) => stored.get(key) ?? null,
  setItem: (key: string, value: string) => { stored.set(key, value) },
  removeItem: (key: string) => { stored.delete(key) },
})

const CWD = "/w/repo"
const AT = "2026-01-01T00:00:00Z"

function openFileCall(id: string, turn: string): TranscriptItem {
  return { id, turn, at: AT, type: "tool_call", callId: id, name: "pi.custom/open-file", input: {} }
}

function openFileResult(id: string, turn: string, path: string): TranscriptItem {
  const output = JSON.stringify({ content: `The user opened ${path}`, display: true, details: { path } })
  return { id: `${id}:result`, turn, at: AT, type: "tool_result", callId: id, output, isError: false }
}

async function openThread(threadId: string, items: TranscriptItem[]) {
  backend.threads.set(threadId, { summary: threadSummary(threadId, { cwd: CWD }), items })
  render(<ThreadView threadId={threadId} cwd={CWD} />)
  const thread = socket()
  await waitFor(() => expect(liveThread(threadId).store.get().isLoaded).toBe(true))
  return thread
}

describe("Pi /files in a thread view", () => {
  beforeAll(() => installFakeThreadBackend())
  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
    openFile.mockClear()
    document.body.replaceChildren()
  })

  it("opens a live open-file item's path in the file panel once", async () => {
    const thread = await openThread("t-live", [userItem("u1", "turn-1", "/files")])

    thread.emit("t-live", { type: "item.added", item: openFileCall("open-1", "turn-1") })
    thread.emit("t-live", { type: "item.updated", item: openFileResult("open-1", "turn-1", `${CWD}/src/app.ts`) })
    await waitFor(() => expect(openFile).toHaveBeenCalledWith(`${CWD}/src/app.ts`))
    thread.emit("t-live", { type: "item.updated", item: openFileResult("open-1", "turn-1", `${CWD}/src/app.ts`) })
    await act(() => liveThread("t-live").reread())

    expect(openFile).toHaveBeenCalledTimes(1)
  })

  it("never opens an open-file item the transcript loads", async () => {
    await openThread("t-loaded", [
      userItem("u1", "turn-1", "/files"), openFileCall("open-1", "turn-1"), openFileResult("open-1", "turn-1", `${CWD}/src/app.ts`),
    ])
    await act(() => liveThread("t-loaded").reread())

    expect(screen.getByRole("button", { name: /Opened src\/app\.ts/ })).toBeTruthy()
    expect(openFile).not.toHaveBeenCalled()
  })

  it("opens the file again when its row is clicked", async () => {
    await openThread("t-click", [
      userItem("u1", "turn-1", "/files"), openFileCall("open-1", "turn-1"), openFileResult("open-1", "turn-1", `${CWD}/src/app.ts`),
    ])

    fireEvent.click(await screen.findByRole("button", { name: /Opened src\/app\.ts/ }))

    expect(openFile).toHaveBeenCalledWith(`${CWD}/src/app.ts`)
  })
})
