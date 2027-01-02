// The PDF viewer's zoom menu opens above everything else on the page, so that no pane cuts it off.
import { fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { PdfZoomControls } from "@/components/content/pdf/PdfZoomControls"

afterEach(() => {
  vi.restoreAllMocks()
  Reflect.deleteProperty(HTMLElement.prototype, "showPopover")
})

it("opens the zoom menu in the browser's top layer", () => {
  // jsdom has neither layout nor popovers
  const showPopover = vi.fn()
  Object.defineProperty(HTMLElement.prototype, "showPopover", { configurable: true, value: showPopover })
  vi.spyOn(HTMLElement.prototype, "offsetParent", "get").mockImplementation(function (this: HTMLElement) { return this.closest(".relative") })
  const zoom = { zoom: 1, maxZoom: 3, step: () => {}, zoomAt: () => {} } as unknown as Parameters<typeof PdfZoomControls>[0]["zoom"]
  render(<>
    <style>{".absolute { position: absolute }"}</style>
    <PdfZoomControls hostRef={{ current: null }} zoom={zoom} topInset={0} pageRightGap={0} lightPaper={false} setLightPaper={() => {}} />
  </>)

  fireEvent.click(screen.getByRole("button", { name: "100%" }))

  expect(showPopover.mock.contexts).toEqual([screen.getByRole("menu", { name: "Zoom" })])
})
