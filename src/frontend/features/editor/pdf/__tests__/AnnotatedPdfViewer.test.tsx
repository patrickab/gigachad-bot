// The annotated PDF viewer on a faked react-pdf: following the file and recovering annotations that did not load.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterAll, beforeEach, expect, it, vi } from "vitest"
import { stubFakeSocket } from "@/__tests__/fakeSocket"
import { drawPage, fakePdf, loadPdf, stubPdfViewerBrowser } from "@/components/content/__tests__/fakeReactPdf"
import { ApiError, announceFileChange, fileViewerRawUrl } from "@/lib/client"
import { emptyCanvasDoc } from "@/lib/domain/canvasDocument"
import { AnnotatedPdfViewer } from "../AnnotatedPdfViewer"

const api = vi.hoisted(() => ({ openPdfAnnotations: vi.fn(), loadCanvasSnapshot: vi.fn() }))

vi.mock("react-pdf", () => import("@/components/content/__tests__/fakeReactPdf"))
vi.mock("@/lib/client/api/canvases", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api/canvases")>(), ...api,
}))
stubPdfViewerBrowser()

const PATH = "project/paper.pdf"
const FIRST_URL = fileViewerRawUrl(PATH)
const STROKE = { id: "s1", page: 1, color: "#123456", width: 2, points: [[10, 10, 0.5], [60, 60, 0.5]] }

const inkOf = (container: HTMLElement) => container.querySelectorAll('.pdf-ink path[fill="#123456"]')
const changedUrl = () => [...fakePdf.documents.keys()].find((url) => url !== FIRST_URL)

beforeEach(() => {
  stubFakeSocket()
  api.openPdfAnnotations.mockReset().mockResolvedValue("pdf-annotation/first.canvas")
  api.loadCanvasSnapshot.mockReset().mockResolvedValue({ revision: 1, document: { ...emptyCanvasDoc(), strokes: [STROKE] } })
})
afterAll(() => { vi.unstubAllGlobals() })

it("replaces the shown pages in the same scroller once a changed file has drawn, with the annotations of its new content", async () => {
  const { container } = render(<AnnotatedPdfViewer path={PATH} />)
  await loadPdf(FIRST_URL)
  await waitFor(() => expect(inkOf(container)).toHaveLength(1))
  const scroller = container.querySelector(".pdf-scroll")

  api.openPdfAnnotations.mockResolvedValue("pdf-annotation/second.canvas")
  api.loadCanvasSnapshot.mockResolvedValue({ revision: 1, document: emptyCanvasDoc() })
  act(() => announceFileChange(PATH))
  await waitFor(() => expect(changedUrl()).toBeDefined())
  const secondUrl = changedUrl()!
  await loadPdf(secondUrl)
  expect(screen.getByTestId(`${FIRST_URL}#1`)).toBeInTheDocument()

  await drawPage(secondUrl, 1)
  await drawPage(secondUrl, 2)
  await waitFor(() => expect(screen.queryByTestId(`${FIRST_URL}#1`)).toBeNull())
  expect(screen.getByTestId(`${secondUrl}#1`)).toBeInTheDocument()
  expect(container.querySelector(".pdf-scroll")).toBe(scroller)
  await waitFor(() => expect(inkOf(container)).toHaveLength(0))
})

it("keeps the drawn PDF when the file is reported with its content unchanged", async () => {
  const { container } = render(<AnnotatedPdfViewer path={PATH} />)
  await loadPdf(FIRST_URL)
  await waitFor(() => expect(inkOf(container)).toHaveLength(1))

  await act(async () => announceFileChange(PATH))
  expect(api.openPdfAnnotations).toHaveBeenCalledTimes(2)
  expect(changedUrl()).toBeUndefined()
})

it.each([
  ["annotation lookup", api.openPdfAnnotations],
  ["annotation read", api.loadCanvasSnapshot],
])("shows a notice after a failed %s, whose retry brings the ink back", async (_step, request) => {
  request.mockRejectedValueOnce(new ApiError("refused", 400))
  const { container } = render(<AnnotatedPdfViewer path={PATH} />)
  await loadPdf(FIRST_URL)

  expect(await screen.findByRole("alert")).toHaveTextContent(/annotations/)
  expect(inkOf(container)).toHaveLength(0)

  fireEvent.click(screen.getByRole("button", { name: "Retry" }))
  await waitFor(() => expect(inkOf(container)).toHaveLength(1))
  expect(screen.queryByRole("alert")).toBeNull()
})
