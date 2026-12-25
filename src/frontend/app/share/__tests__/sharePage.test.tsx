// The share page with the real canvas editor; only the backend calls are faked.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { render, screen } from "@testing-library/react"
import SharePage from "@/app/share/page"
import { emptyCanvasDoc } from "@/lib/domain/canvasDocument"

vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client")>(),
  readSharedResource: async () => ({ view: "canvas", name: "board.canvas" }),
  loadCanvasSnapshot: async () => ({ revision: 0, document: emptyCanvasDoc() }),
  subscribeToCanvasMutationBatches: () => () => {},
}))

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", ResizeObserverStub)
  window.location.hash = "secret"
})

afterEach(() => {
  vi.unstubAllGlobals()
  window.location.hash = ""
})

it("renders the canvas editor for a canvas link", async () => {
  render(<SharePage />)
  expect(await screen.findByRole("button", { name: "Add to canvas" })).toBeInTheDocument()
})
