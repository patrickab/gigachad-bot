// The share page with the real canvas editor; only the backend calls are faked.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { fireEvent, render, screen } from "@testing-library/react"
import SharePage from "@/app/share/page"
import { ApiError, readSharedResource } from "@/lib/client"
import { emptyCanvasDoc } from "@/lib/domain/canvasDocument"

vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client")>(),
  readSharedResource: vi.fn(async () => ({ view: "canvas", name: "board.canvas" })),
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

it("offers a retry after a failed load, which then shows the resource", async () => {
  vi.mocked(readSharedResource).mockRejectedValueOnce(new ApiError("Bad Gateway", 502))
  render(<SharePage />)
  fireEvent.click(await screen.findByRole("button", { name: "Retry" }))
  expect(await screen.findByRole("button", { name: "Add to canvas" })).toBeInTheDocument()
})

it("calls a link the backend does not know invalid", async () => {
  vi.mocked(readSharedResource).mockRejectedValueOnce(new ApiError("Not found", 404))
  render(<SharePage />)
  expect(await screen.findByText("This link is invalid or was revoked")).toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument()
})
