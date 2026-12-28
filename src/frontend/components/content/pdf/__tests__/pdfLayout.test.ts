import { describe, expect, it } from "vitest"
import { openPage, type PdfDocument } from "../pdfLayout"

/** A document whose pages fail to load. */
const failingDocument = (destroyed: boolean) =>
  ({ loadingTask: { destroyed }, getPage: () => Promise.reject(new Error("no page")) }) as unknown as PdfDocument

describe("openPage", () => {
  it("answers no page for a closed document", async () => {
    await expect(openPage(failingDocument(true), 1)).resolves.toBeNull()
  })

  it("passes on every other failure", async () => {
    await expect(openPage(failingDocument(false), 1)).rejects.toThrow("no page")
  })
})
