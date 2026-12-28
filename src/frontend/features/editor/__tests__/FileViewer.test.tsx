import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { ApiError, loadFileViewerText } from "@/lib/client"
import { FileViewer } from "../FileViewer"

vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<object>(), loadFileViewerText: vi.fn() }))
vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })

afterEach(cleanup)

function highlight(path: string) {
  render(<FileViewer files={[path]} onSelect={() => {}} onClose={() => {}} />)
}

it.each([
  [415, "This is not a text file."],
  [403, "This file is outside the folders gigachad-bot can read."],
  [500, "Could not load this file."],
])("a read refused with %i shows its reason in the preview", async (status, reason) => {
  vi.mocked(loadFileViewerText).mockRejectedValue(new ApiError("refused", status))
  highlight("/repo/archive.zip")
  expect(await screen.findByText(reason)).toBeInTheDocument()
  expect(screen.queryByText("Loading preview…")).toBeNull()
})

it("an empty file shows as empty, without a reason", async () => {
  vi.mocked(loadFileViewerText).mockResolvedValue("")
  highlight("/repo/empty.txt")
  await vi.waitFor(() => expect(document.querySelector("pre")).toBeEmptyDOMElement())
  expect(screen.queryByText("Could not load this file.")).toBeNull()
})
