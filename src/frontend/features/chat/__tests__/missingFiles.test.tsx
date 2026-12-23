// A chat whose stored files are gone: each one says it is missing, the message around it stays.
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import type { Attachment, SandboxOutputRecord } from "@/lib/domain/types"

vi.mock("@/components/content/PlotElement", () => ({ PlotElement: () => null }))

import { ChatMessage } from "@/features/chat/messages/ChatMessage"
import { SandboxOutputElement } from "@/features/chat/messages/SandboxOutputElement"

const attachment: Attachment = { name: "img-01.png", mime: "image/png", url: "http://backend/api/assets/attachment/chat/c1/img-01.png", active: true }
const output: SandboxOutputRecord = {
  display_id: null,
  title: null,
  text: null,
  mime_bundle: { "image/png": { asset_path: "sandbox/run/curve.png", size_bytes: 10 } as SandboxOutputRecord["mime_bundle"][string] },
}

describe("missing chat files", () => {
  it("names a missing image attachment and keeps the message", () => {
    render(<ChatMessage role="user" content="What does this show?" attachments={[attachment]} index={0} />)
    expect(screen.queryByText("File missing")).toBeNull()

    fireEvent.error(screen.getByAltText("img-01.png"))

    expect(screen.getByText("File missing")).toBeInTheDocument()
    expect(screen.getByText("img-01.png")).toBeInTheDocument()
    expect(screen.getByText("What does this show?")).toBeInTheDocument()
  })

  it("names a missing sandbox output image and keeps what surrounds it", () => {
    render(<div>Loss curve<SandboxOutputElement output={output} /></div>)

    fireEvent.error(screen.getByRole("img"))

    expect(screen.getByText("File missing")).toBeInTheDocument()
    expect(screen.getByText("curve.png")).toBeInTheDocument()
    expect(screen.getByText("Loss curve")).toBeInTheDocument()
  })
})
