// The LaTeX PDF pane while a new build replaces the shown PDF: progress until it has drawn, or its load error.
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, createEvent, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { drawPage, fakePdf, loadPdf, stubPdfViewerBrowser } from "@/components/content/__tests__/fakeReactPdf"
import { LatexPdfPane } from "../LatexPdfPane"

vi.mock("react-pdf", () => import("@/components/content/__tests__/fakeReactPdf"))
stubPdfViewerBrowser()

// Unmounted before the fake timers go
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

const paneOf = (url: string) =>
  <LatexPdfPane url={url} documentKey="main.tex" building={false} emptyMessage={null} pageBox={{ width: 600, top: 0, bottom: 0 }} />

async function draw(file: string) {
  await drawPage(file, 1)
  await drawPage(file, 2)
}

/** The pane with `a.pdf` on screen and `b.pdf` as the new build. */
async function showRebuild() {
  const view = render(paneOf("a.pdf"))
  await loadPdf("a.pdf")
  await draw("a.pdf")
  view.rerender(paneOf("b.pdf"))
  await waitFor(() => expect(fakePdf.documents.has("b.pdf")).toBe(true))
}

describe("LatexPdfPane", () => {
  it("keeps the Escape that clears a marked gap from closing the document", () => {
    const onClear = vi.fn()
    const paneWith = (marked: number | null) => <LatexPdfPane url={null} documentKey="main.tex" building={false} emptyMessage="No PDF" pageBox={{ width: 600, top: 0, bottom: 0 }} slideGap={{ marked, onChoose: () => {}, onClear }} />
    const { rerender } = render(paneWith(1))
    const pressEscape = () => {
      const press = createEvent.keyDown(screen.getByText("No PDF"), { key: "Escape" })
      fireEvent(screen.getByText("No PDF"), press)
      return press.defaultPrevented
    }
    expect(pressEscape()).toBe(true)
    expect(onClear).toHaveBeenCalledOnce()
    rerender(paneWith(null))
    expect(pressEscape()).toBe(false)
  })

  it("shows the progress until the new PDF has drawn, however long that takes", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    await showRebuild()
    await loadPdf("b.pdf")

    await act(() => vi.advanceTimersByTimeAsync(60_000))
    expect(screen.getByRole("progressbar")).toBeInTheDocument()

    await draw("b.pdf")
    await waitFor(() => expect(screen.queryByRole("progressbar")).toBeNull())
    expect(screen.queryByTestId("a.pdf#1")).toBeNull()
  })

  it("ends the progress and shows the load error when the new PDF cannot be loaded", async () => {
    await showRebuild()

    await act(async () => fakePdf.documents.get("b.pdf")?.fail())

    expect(screen.queryByRole("progressbar")).toBeNull()
    expect(screen.getByText("Failed to load PDF file.")).toBeInTheDocument()
    expect(screen.queryByTestId("a.pdf#1")).toBeNull()
  })
})
