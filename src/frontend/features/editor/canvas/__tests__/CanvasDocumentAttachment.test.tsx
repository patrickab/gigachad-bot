// A document window on the canvas while its file changes: new content, the last content meanwhile and after a failed read.
import { act, render, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { announceFileChange } from "@/lib/client"

const api = vi.hoisted(() => ({ loadFileViewerText: vi.fn() }))

vi.mock("@/lib/client/api/fileroots", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api/fileroots")>(), ...api,
}))

import { CanvasDocumentAttachment } from "../attachments/CanvasDocumentAttachment"

const PATH = "project/note.md"

const showNote = async (isGuest = false) => {
  render(<CanvasDocumentAttachment path={PATH} isGuest={isGuest} hostScale={1} plotFrame={null} />)
  expect(await screen.findByText("First version")).toBeInTheDocument()
}

beforeEach(() => { api.loadFileViewerText.mockReset().mockResolvedValueOnce("First version") })

it("keeps the old content until the changed file is read", async () => {
  await showNote()
  const changed = Promise.withResolvers<string>()
  api.loadFileViewerText.mockReturnValueOnce(changed.promise)

  await act(async () => announceFileChange(PATH))
  expect(api.loadFileViewerText).toHaveBeenCalledTimes(2)
  expect(screen.getByText("First version")).toBeInTheDocument()

  await act(async () => changed.resolve("Second version"))
  expect(await screen.findByText("Second version")).toBeInTheDocument()
  expect(screen.queryByText("First version")).toBeNull()
})

it("keeps the old content when the changed file cannot be read", async () => {
  await showNote()
  api.loadFileViewerText.mockRejectedValueOnce(new Error("gone"))
  await act(async () => announceFileChange(PATH))
  expect(api.loadFileViewerText).toHaveBeenCalledTimes(2)
  expect(screen.getByText("First version")).toBeInTheDocument()
})

it("does not follow the file for a share link's visitor", async () => {
  await showNote(true)
  await act(async () => announceFileChange(PATH))
  expect(api.loadFileViewerText).toHaveBeenCalledTimes(1)
})
