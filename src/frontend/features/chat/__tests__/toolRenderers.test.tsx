import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { ToolCallRecord } from "@/lib/domain/types"

vi.mock("@/components/content/PlotElement", () => ({
  PlotElement: () => <div data-testid="plot" />,
}))

vi.mock("@gigachad/chat-ui", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@gigachad/chat-ui")>()),
  CodeBlock: ({ codeString }: { codeString: string }) => <div data-testid="code-block">{codeString}</div>,
}))

vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: ({ content }: { content: string }) => <div data-testid="mermaid-diagram">{content}</div>,
}))

import { ChatToolCall } from "@/features/chat/toolRenderers"

describe("chat tool rows: sandbox plots", () => {
  it("surfaces a failed plot's error without opening its row", () => {
    render(<ChatToolCall record={{ id: "plot-2", name: "sandbox_plot", arguments: { brief: "Plot it" }, status: "error", error: "Kernel died" }} />)

    expect(screen.getByRole("button", { name: /interactive plot/i })).toHaveAttribute("aria-expanded", "false")
    expect(screen.getByText("Kernel died")).toBeInTheDocument()
  })

  it("renders an unknown saved tool name as a generic call", () => {
    render(<ChatToolCall record={{ id: "legacy-1", name: "legacy_tool", arguments: { topic: "archived" }, status: "done" }} />)

    const tool = screen.getByRole("button", { name: /legacy_tool/i })
    fireEvent.click(tool)
    fireEvent.click(screen.getByRole("button", { name: "Show full input" }))

    expect(screen.getByText("topic")).toBeInTheDocument()
  })
})
