// The row of a chat's tool call: plots, a failed plot's error, and a saved call of a tool that no longer exists.
import { fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ChatToolCall } from "@/features/chat/toolRenderers"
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

  it("draws a stored figure and one an older chat holds itself", async () => {
    const fetch = vi.fn(async () => Response.json({ data: ["stored"] }))
    vi.stubGlobal("fetch", fetch)
    const stored = plot({ figureAsset: "sandbox/assets/abc" })
    const held = plot({ figure: { data: ["held"] } })
    render(<><ChatToolCall record={stored} /><ChatToolCall record={held} /></>)

    expect(await screen.findByText('figure {"data":["stored"]}')).toBeInTheDocument()
    expect(screen.getByText('figure {"data":["held"]}')).toBeInTheDocument()
    expect(fetch).toHaveBeenCalledExactlyOnceWith(expect.stringContaining("/api/assets/sandbox/assets/abc"), expect.anything())
  })

  it("says under a plot when its model could not look at it", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ data: ["stored"] })))
    const shown = (id: string, isUnseen: boolean): ToolCallRecord =>
      ({ id, name: "show_plot", arguments: {}, status: "done", detail: { title: "Sine", script: "fig", figureAsset: "sandbox/assets/abc", isUnseen } })
    render(<><ChatToolCall record={shown("a", true)} /><ChatToolCall record={shown("b", false)} /></>)

    expect(await screen.findAllByText('figure {"data":["stored"]}')).toHaveLength(2)
    expect(screen.getAllByText(/cannot see images/)).toHaveLength(1)
  })

  it("shows a draft as its image, without drawing a plot", () => {
    const fetch = vi.fn()
    vi.stubGlobal("fetch", fetch)
    const detail = { title: "Sine", script: "fig", draft: 2, imageAsset: "sandbox/assets/png" }
    render(<ChatToolCall record={{ id: "d", name: "show_plot", arguments: { script: "fig" }, status: "done", summary: "Draft 2", detail }} />)

    expect(screen.getByRole("img", { name: "Sine, draft 2" })).toHaveAttribute("src", expect.stringContaining("/assets/sandbox/assets/png"))
    expect(fetch).not.toHaveBeenCalled()
  })

  it("shows a memory call as the row agent threads show", () => {
    render(<ChatToolCall record={{ id: "m-1", name: "memory_remember", arguments: { fact: "Likes tea", topic: "drinks" }, status: "done" }} />)

    expect(screen.getByText("saved · drinks")).toBeInTheDocument()
  })

  it("shows the text a tool without a view of its own answered with", () => {
    render(<ChatToolCall record={{ id: "n-1", name: "new_tool", arguments: {}, status: "done", summary: "Done", detail: { text: "two notes" } }} />)

    fireEvent.click(screen.getByRole("button", { name: /new tool/i }))

    expect(screen.getByText("two notes")).toBeInTheDocument()
  })

  it("renders an unknown saved tool name as a generic call", () => {
    render(<ChatToolCall record={{ id: "legacy-1", name: "legacy_tool", arguments: { topic: "archived" }, status: "done" }} />)

    const tool = screen.getByRole("button", { name: /legacy tool/i })
    fireEvent.click(tool)
    fireEvent.click(screen.getByRole("button", { name: "Show full input" }))

    expect(screen.getByText("topic")).toBeInTheDocument()
  })
})
