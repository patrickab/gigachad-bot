import { act, render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { HTML_FRAME_HEIGHT_MESSAGE, HtmlFrame } from "@/components/content/HtmlFrame"

const DOCUMENT = "<!doctype html><p>chart</p>"

function renderFrame(maxHeightPx?: number): HTMLIFrameElement {
  render(<HtmlFrame html={DOCUMENT} title="Chart" maxHeightPx={maxHeightPx} />)
  return screen.getByTitle("Chart") as HTMLIFrameElement
}

function postHeight(source: Window | null, height: number) {
  act(() => {
    window.dispatchEvent(new MessageEvent("message", { data: { type: HTML_FRAME_HEIGHT_MESSAGE, height }, source }))
  })
}

describe("HtmlFrame", () => {
  it("sandboxes the document without same-origin access and carries it", () => {
    const frame = renderFrame()
    expect(frame.getAttribute("sandbox")).toBe("allow-scripts")
    const frameDocument = frame.getAttribute("srcdoc") ?? ""
    expect(frameDocument.startsWith("<!doctype html>")).toBe(true)
    expect(frameDocument).toContain("connect-src 'none'")
    expect(frameDocument.endsWith("<p>chart</p>")).toBe(true)
  })

  it("takes the height the frame reports, up to the cap", () => {
    const frame = renderFrame(300)
    postHeight(frame.contentWindow, 120)
    expect(frame.style.height).toBe("120px")
    postHeight(frame.contentWindow, 900)
    expect(frame.style.height).toBe("300px")
  })

  it("ignores a height message from another window", () => {
    const frame = renderFrame()
    postHeight(frame.contentWindow, 120)
    postHeight(window, 400)
    expect(frame.style.height).toBe("120px")
  })
})
