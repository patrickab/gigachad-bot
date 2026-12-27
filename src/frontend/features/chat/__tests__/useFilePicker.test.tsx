// The mounted-file picker's failures: a listing or an attach that fails is told with its cause, and the next success clears it.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { act, cleanup, renderHook } from "@testing-library/react"
import { useState } from "react"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"

const { listRootFiles, attachReference } = vi.hoisted(() => ({ listRootFiles: vi.fn(), attachReference: vi.fn() }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fileRootsEnabled: async () => ({ enabled: true }),
  listRootFiles,
  attachReference,
}))

const LISTING = { enabled: true, files: [{ path: "/mnt/notes.md" }] }
const addAttachment = vi.fn()

/** The picker of a chat that has messages, with the notice it tells. */
async function renderPicker() {
  // A fresh module: it keeps the last listing for every tab
  vi.resetModules()
  const { useFilePicker } = await import("@/features/chat/useFilePicker")
  const chatInputRef = { current: { addAttachment } as unknown as ChatInputHandle }
  const track = <T,>(work: () => Promise<T>) => work()
  const onOpenItem = () => {}
  const rendered = renderHook(() => {
    const [notice, tell] = useState("")
    return { notice, ...useFilePicker({ hasMessages: true, chatInputRef, track, tell, onOpenItem }) }
  })
  await act(async () => {})
  return rendered.result
}

beforeEach(() => {
  listRootFiles.mockResolvedValue(LISTING)
  attachReference.mockResolvedValue({ name: "notes.md" })
})
afterEach(() => {
  cleanup()
  vi.resetAllMocks()
})

it("tells why the files could not be listed, in place of an empty picker, until a listing succeeds", async () => {
  listRootFiles.mockRejectedValueOnce(new Error("mount is gone"))
  const picker = await renderPicker()

  await act(async () => picker.current.openFilePicker())
  expect(picker.current.notice).toContain("mount is gone")
  expect(picker.current.filePickerOpen).toBe(false)

  await act(async () => picker.current.openFilePicker())
  expect(picker.current.notice).toBe("")
  expect(picker.current.filePickerOpen).toBe(true)
  expect(picker.current.rootFiles.files).toEqual(LISTING.files)
})

it("tells why a picked file was not attached, until one is", async () => {
  attachReference.mockRejectedValueOnce(new Error("permission denied"))
  const picker = await renderPicker()

  await act(() => picker.current.handleFileSelect("/mnt/notes.md"))
  expect(picker.current.notice).toMatch(/notes\.md.*permission denied/)
  expect(addAttachment).not.toHaveBeenCalled()

  await act(() => picker.current.handleFileSelect("/mnt/notes.md"))
  expect(picker.current.notice).toBe("")
  expect(addAttachment).toHaveBeenCalledOnce()
})
