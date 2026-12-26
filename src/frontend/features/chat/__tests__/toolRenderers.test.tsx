// The row of a chat's tool call: plots, a failed plot's error, and a saved call of a tool that no longer exists.
import { fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ChatToolCall } from "@/features/chat/toolRenderers"
import { toolArtifactDocument } from "@/features/chat/attachments"
import type { ToolCallRecord } from "@/lib/domain/types"

vi.mock("@/components/content/PlotElement", () => ({ PlotElement: ({ figure }: { figure: unknown }) => <div>figure {JSON.stringify(figure)}</div> }))

afterEach(() => vi.unstubAllGlobals())

describe("chat tool rows: sandbox plots", () => {
  it("surfaces a failed plot's error without opening its row", () => {
    render(<ChatToolCall record={{ id: "plot-2", name: "sandbox_plot", arguments: { brief: "Plot it" }, status: "error", error: "Kernel died" }} />)

    expect(screen.getByRole("button", { name: /interactive plot/i })).toHaveAttribute("aria-expanded", "false")
    expect(screen.getByText("Kernel died")).toBeInTheDocument()
  })

  const plot = (detail: ToolCallRecord["detail"]): ToolCallRecord => ({ id: "plot-1", name: "sandbox_plot", arguments: {}, status: "done", detail })

  it("draws a stored figure and one an older chat holds itself, and makes a document of either", async () => {
    const fetch = vi.fn(async () => Response.json({ data: ["stored"] }))
    vi.stubGlobal("fetch", fetch)
    const stored = plot({ figureAsset: "sandbox/assets/abc" })
    const held = plot({ figure: { data: ["held"] } })
    render(<><ChatToolCall record={stored} /><ChatToolCall record={held} /></>)

    expect(await screen.findByText('figure {"data":["stored"]}')).toBeInTheDocument()
    expect(screen.getByText('figure {"data":["held"]}')).toBeInTheDocument()
    expect(fetch).toHaveBeenCalledExactlyOnceWith(expect.stringContaining("/api/assets/sandbox/assets/abc"), expect.anything())
    expect(JSON.parse((await toolArtifactDocument(stored))!.content)).toEqual({ data: ["stored"] })
    expect(JSON.parse((await toolArtifactDocument(held))!.content)).toEqual({ data: ["held"] })
  })

  it("renders an unknown saved tool name as a generic call", () => {
    render(<ChatToolCall record={{ id: "legacy-1", name: "legacy_tool", arguments: { topic: "archived" }, status: "done" }} />)

    const tool = screen.getByRole("button", { name: /legacy_tool/i })
    fireEvent.click(tool)
    fireEvent.click(screen.getByRole("button", { name: "Show full input" }))

    expect(screen.getByText("topic")).toBeInTheDocument()
  })
})
