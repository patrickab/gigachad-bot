// What a PDF that did not load shows, with the errors the installed pdf.js itself raises for the backend's answers.
import { pathToFileURL } from "node:url"
import path from "node:path"
import { render, screen } from "@testing-library/react"
import { pdfjs } from "react-pdf"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { PdfLoadFailure } from "@/components/content/pdf/PdfLoadFailure"

const PDF_URL = "http://localhost/api/assets/report.pdf"

/** The error pdf.js rejects with when the backend answers `status` for the PDF. */
async function loadErrorForStatus(status: number): Promise<Error> {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status })))
  return pdfjs.getDocument({ url: PDF_URL }).promise.then(
    () => { throw new Error(`Expected the PDF not to load for status ${status}`) },
    (error: Error) => error,
  )
}

describe("PdfLoadFailure", () => {
  const originalWorkerSrc = pdfjs.GlobalWorkerOptions.workerSrc

  beforeEach(() => {
    const workerPath = path.resolve("node_modules/pdfjs-dist/build/pdf.worker.mjs")
    pdfjs.GlobalWorkerOptions.workerSrc = pathToFileURL(workerPath).href
  })
  afterEach(() => {
    pdfjs.GlobalWorkerOptions.workerSrc = originalWorkerSrc
    vi.unstubAllGlobals()
  })

  it("shows a missing file as missing, with its name", async () => {
    render(<PdfLoadFailure url={PDF_URL} error={await loadErrorForStatus(404)} />)
    expect(screen.getByText("File missing")).toBeTruthy()
    expect(screen.getByText("report.pdf")).toBeTruthy()
  })

  it("shows a server error as a plain message", async () => {
    const error = await loadErrorForStatus(500)
    expect(error.name).toBe("ResponseException")
    render(<PdfLoadFailure url={PDF_URL} error={error} />)
    expect(screen.getByText("Failed to load PDF file.")).toBeTruthy()
    expect(screen.queryByText("File missing")).toBeNull()
  })
})
