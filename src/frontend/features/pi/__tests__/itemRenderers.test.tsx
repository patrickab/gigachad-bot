import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { renderHarnessItem, type HarnessItem } from "@/features/threads/renderers"
import type { Json } from "@/features/threads/types"
import "../BrainstormDiffNotice"
import "../FactoryNotices"
import "../PrunedContext"
import "../ShellNotices"
import "../SubagentMessages"
import "../VideoPreview"

const FALLBACK_TEXT = "fallback"
const video = { path: "clip.mp4", durationSeconds: 3, width: 320, height: 240, fps: 25, frames: [{ seconds: 0, image: { data: "f0", mimeType: "image/jpeg" } }] }

const piPayloads: [customType: string, payload: Json][] = [
  ["brainstorm-diff", { content: "question-3 added", details: { repo: "r", logs: { plan: { from_seq: 2, to_seq: 4 } } } }],
  ["factory-notice", { content: "factory: wave merged\nmore", display: true }],
  ["context-prune-summary", { content: "pruned", details: null }],
  ["interactive-shell-transfer", { content: "Session build completed", details: { sessionId: "build", exitCode: 2 } }],
  ["intercom_message", { content: "**From worker**\nhello", details: { from: { name: "worker" }, bodyText: "hello" } }],
  ["subagent-notify", { content: "done", details: { runs: [{ agent: "scout", status: "done" }] } }],
  ["video-preview", { content: "Video preview: clip", details: { videos: [video] } }],
]

const piItem = (customType: string, payload: Json): HarnessItem => ({ kind: "harness", itemId: "i1", harness: "pi", type: `custom/${customType}`, payload })

describe("Pi custom message renderers as thread item renderers", () => {
  it.each(piPayloads)("renders a pi custom/%s item with its Pi renderer", (customType, payload) => {
    const { container } = render(<>{renderHarnessItem(piItem(customType, payload), () => <p>{FALLBACK_TEXT}</p>)}</>)
    expect(screen.queryByText(FALLBACK_TEXT)).toBeNull()
    expect(container).not.toBeEmptyDOMElement()
  })

  it("leaves an item of another harness to the fallback", () => {
    const [customType, payload] = piPayloads[1]
    render(<>{renderHarnessItem({ ...piItem(customType, payload), harness: "codex" }, () => <p>{FALLBACK_TEXT}</p>)}</>)
    expect(screen.getByText(FALLBACK_TEXT)).toBeTruthy()
  })
})
