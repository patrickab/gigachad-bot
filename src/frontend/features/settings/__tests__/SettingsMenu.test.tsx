// The settings menu's tool sections: each shows only the settings its own tool reads, while that tool is enabled.
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { SettingsMenu } from "@/features/settings/SettingsMenu"

function openMenu(tools: { researchEnabled: boolean; searchEnabled: boolean }) {
  render(
    <SettingsMenu prompts={{}} config={DEFAULT_TAB_CONFIG} onConfigChange={vi.fn()} onEditPrompts={vi.fn()} onOpenPackages={vi.fn()} onOpenMachines={vi.fn()} models={null} {...tools} />,
  )
  fireEvent.click(screen.getByRole("button", { name: "Settings" }))
}

describe("SettingsMenu web search settings", () => {
  it("shows the domain filter and instructions with web search on and Deep Research off", () => {
    openMenu({ researchEnabled: false, searchEnabled: true })

    expect(screen.getByText("Domain filter")).toBeInTheDocument()
    expect(screen.getByText("System instructions")).toBeInTheDocument()
  })

  it("hides them with web search off, also inside the opened Deep Research section", () => {
    openMenu({ researchEnabled: true, searchEnabled: false })
    fireEvent.click(screen.getByRole("button", { name: "Deep Research" }))

    expect(screen.getByText("Report type")).toBeInTheDocument()
    expect(screen.queryByText("Domain filter")).not.toBeInTheDocument()
    expect(screen.queryByText("System instructions")).not.toBeInTheDocument()
  })
})
