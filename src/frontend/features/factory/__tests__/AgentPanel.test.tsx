import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { draftText, pressKey, sendText, typeInto } from "@/components/ui/__tests__/composerDriver"
import { factoryTask } from "./factoryTask"

const api = vi.hoisted(() => ({
  callFactory: vi.fn<(action: string, params: Record<string, unknown>) => Promise<unknown>>(),
  uploadFactoryImage: vi.fn(async (image: File) => `/stored/${image.name}`),
}))

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/editor/FilePanel", () => ({
  FilePanel: ({ label, children }: { label: string; children: ReactNode }) => <section aria-label={label}>{children}</section>,
}))

import { AgentPanel } from "@/features/factory/AgentPanel"

function renderPanel(canMessage = true, task = factoryTask("t1")) {
  const onSent = vi.fn()
  const entries = [{ at: "", kind: "coder", data: { text: "Added the toggle." } }] as const
  render(<AgentPanel task={task} entries={entries} timelineError="" canMessage={canMessage} onSent={onSent} onClose={vi.fn()} />)
  return { onSent, box: screen.queryByLabelText("Message to the coder")! }
}

beforeEach(() => {
  api.callFactory.mockReset().mockResolvedValue({})
  // The composer fits its height to the text
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe("AgentPanel", () => {
  it("shows the task's timeline above the message box", () => {
    renderPanel()
    expect(screen.getByText("Added the toggle.")).toBeTruthy()
  })

  it("sends a message to the core on Enter or Ctrl+Enter, a newline with Shift+Enter, and clears the box once sent", async () => {
    const { onSent, box } = renderPanel()
    typeInto(box, "Also")
    pressKey(box, "Enter", { shiftKey: true })
    pressKey(box, "Enter", { shiftKey: true })
    expect(draftText(box)).toBe("Also\n\n")
    expect(api.callFactory).not.toHaveBeenCalled()

    sendText(box, "Also the README")
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("tasks.message", { id: "t1", text: "Also the README" }))
    await waitFor(() => expect(draftText(box)).toBe(""))
    expect(onSent).toHaveBeenCalledTimes(1)
  })

  it("sends a pasted image as a stored path with the message", async () => {
    const { box } = renderPanel()
    typeInto(box, "Like this")
    fireEvent.paste(box, { clipboardData: { files: [new File(["x"], "shot.png", { type: "image/png" })] } })
    expect(screen.getByText("shot.png")).toBeTruthy()

    pressKey(box, "Enter", { ctrlKey: true })

    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("tasks.message", { id: "t1", text: "Like this\n\nImages (open them with the read tool):\n- /stored/shot.png" }))
    await waitFor(() => expect(screen.queryByText("shot.png")).toBeNull())
  })

  it("keeps the text and shows the core's refusal", async () => {
    api.callFactory.mockRejectedValue(new Error("task t1 is merging, send the message when the merge has ended"))
    const { onSent, box } = renderPanel()
    sendText(box, "Wait")

    expect(await screen.findByRole("alert")).toHaveTextContent("task t1 is merging")
    expect(draftText(box)).toBe("Wait")
    expect(onSent).not.toHaveBeenCalled()
  })

  it("answers a coder's question with the message", async () => {
    const { box } = renderPanel(true, factoryTask("t1", { state: "waiting_answer", running: false, question: "Keep the flag?" }))
    sendText(box, "Drop it")

    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("tasks.message", { id: "t1", text: "Drop it" }))
  })

  it("disables the box while the task takes no message", () => {
    const { box } = renderPanel(false)
    expect(box).toHaveAttribute("aria-disabled", "true")
  })
})
