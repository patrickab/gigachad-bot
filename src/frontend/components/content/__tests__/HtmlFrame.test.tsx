import { act, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { HTML_FRAME_ERROR_MESSAGE, HtmlFrame } from "@/components/content/HtmlFrame"

const DOCUMENT = "<!doctype html><p>chart</p>"

function renderFrame(onScriptError?: (message: string) => void): HTMLIFrameElement {
  render(<HtmlFrame html={DOCUMENT} title="Chart" onScriptError={onScriptError} />)
  return screen.getByTitle("Chart") as HTMLIFrameElement
}

function postScriptError(source: Window | null, message: string) {
  act(() => {
    window.dispatchEvent(new MessageEvent("message", { data: { type: HTML_FRAME_ERROR_MESSAGE, message }, source }))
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

  it("ignores a message from another window than the frame's", () => {
    const onScriptError = vi.fn()
    const frame = renderFrame(onScriptError)
    postScriptError(window, "foreign")
    postScriptError(frame.contentWindow, "own")
    expect(onScriptError.mock.calls).toEqual([["own"]])
  })
})
