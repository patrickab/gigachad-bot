// Images a tool call returned show on the phone without a tap, once, also when its steps are open.
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import type { StepItem } from "../thread/transcriptRows"
import { StepGroup } from "../thread/transcriptParts"

const call = (callId: string): StepItem => ({
  kind: "toolCall", itemId: callId, callId, toolName: "codemode", args: { code: "image(shot)" },
  result: { content: "", isError: false, images: [{ url: `/images/${callId}`, mimeType: "image/png" }] },
})
const shownImages = (container: HTMLElement) => [...container.querySelectorAll("img")].map((img) => img.getAttribute("src"))

describe("tool images on the phone", () => {
  it("show below a single closed call", () => {
    const { container } = render(<StepGroup steps={[call("one")]} isThreadRunning={false} isLatest={false} />)
    expect(shownImages(container)).toEqual(["/images/one"])
  })

  it("show once below a group of steps, closed and open", () => {
    const { container } = render(<StepGroup steps={[call("one"), call("two")]} isThreadRunning={false} isLatest={false} />)
    expect(shownImages(container)).toEqual(["/images/one", "/images/two"])
    fireEvent.click(screen.getByRole("button", { name: /2 steps/ }))
    expect(shownImages(container)).toEqual(["/images/one", "/images/two"])
  })
})
