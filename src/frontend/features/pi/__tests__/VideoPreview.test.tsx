import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import "../VideoPreview"
import { textOf } from "../renderers"
import { renderCustomMessageItem } from "./customMessageItem"
import type { CustomMessage } from "../types"

const facts = { path: ".pi/pastes/20261119-120000-clip.mp4", durationSeconds: 3, width: 320, height: 240, fps: 25 }
const frame = (seconds: number) => ({ seconds, image: { data: `frame${seconds}`, mimeType: "image/jpeg" } })
const video = { ...facts, frames: [frame(0), frame(62.5)] }

const preview = (details: unknown): CustomMessage => ({ role: "custom", customType: "video-preview", content: "Video preview: clip", display: true, details, timestamp: 2 })
const show = (message: CustomMessage) => render(<>{renderCustomMessageItem(message, () => <p>{textOf(message.content)}</p>)}</>)

describe("video-preview card", () => {
  it("shows each frame with its time and the metadata from the message's details", () => {
    show(preview({ videos: [video] }))
    expect(screen.getByRole("img", { name: `${video.path} at 0:00.0` })).toHaveAttribute("src", "data:image/jpeg;base64,frame0")
    expect(screen.getByRole("img", { name: `${video.path} at 1:02.5` })).toBeInTheDocument()
    expect(screen.getByText("1:02.5")).toBeInTheDocument()
    expect(screen.getByText("20261119-120000-clip.mp4 · 3.0 s · 320×240 · 25 fps")).toBeInTheDocument()
    expect(screen.queryByText("Video preview: clip")).toBeNull()
  })

  it("shows the single frame grid older sessions stored", () => {
    show(preview({ videos: [{ ...facts, columns: 4, rows: 3, image: { data: "grid", mimeType: "image/png" } }] }))
    expect(screen.getByRole("img", { name: `Frames of ${facts.path}` })).toHaveAttribute("src", "data:image/png;base64,grid")
  })

  it("falls back to the message text without usable details", () => {
    show(preview({ videos: [{ path: "x" }] }))
    expect(screen.getByText("Video preview: clip")).toBeInTheDocument()
    expect(screen.queryByRole("img")).toBeNull()
  })
})
