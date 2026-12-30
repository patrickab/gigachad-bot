import { fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import type { ThreadItem } from "@/lib/client"
import { ImageViewerProvider, useDropLeftoverViewerEntry } from "../thread/ImageViewer"
import type { StepItem } from "../thread/transcriptRows"
import { TranscriptItems } from "../thread/TranscriptList"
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

const sent: ThreadItem = { kind: "user", itemId: "sent", text: "look", contextLabels: [], images: [{ url: "/images/sent", mimeType: "image/png" }] }
const transcript = <TranscriptItems items={[sent, call("shot")]} streaming={null} isRunning={false} />
const openImage = (place: number) => fireEvent.click(screen.getAllByRole("button", { name: "Open image" })[place])
const viewerClosed = () => waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())

describe("the phone's image viewer", () => {
  it("opens on the tapped image, counts the swiped one and closes on Back", async () => {
    render(<ImageViewerProvider>{transcript}</ImageViewerProvider>)

    openImage(1)
    const viewer = screen.getByRole("dialog", { name: "Image 2 / 2" })
    expect(shownImages(viewer)).toEqual(["/images/sent", "/images/shot"])

    // jsdom has no layout: the strip gets the width of a phone and is scrolled by hand
    const strip = viewer.querySelector("img")!.parentElement!.parentElement!
    Object.defineProperty(strip, "clientWidth", { value: 400 })
    fireEvent.scroll(strip, { target: { scrollLeft: 0 } })
    expect(viewer).toHaveAccessibleName("Image 1 / 2")

    window.history.back()
    await viewerClosed()
  })

  it("drops the entry a reload left behind", async () => {
    window.history.pushState({ isImageViewer: true }, "")
    renderHook(() => useDropLeftoverViewerEntry())
    await waitFor(() => expect(window.history.state?.isImageViewer).toBeUndefined())
  })
})
