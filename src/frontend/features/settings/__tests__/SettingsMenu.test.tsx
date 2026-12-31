// The settings menu's web search section shows only while that tool is enabled.
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { SettingsMenu } from "@/features/settings/SettingsMenu"

function openMenu(searchEnabled: boolean) {
  render(
    <SettingsMenu prompts={{}} config={DEFAULT_TAB_CONFIG} onConfigChange={vi.fn()} onEditPrompts={vi.fn()} onOpenSchedules={vi.fn()} onOpenStore={vi.fn()} onOpenMachines={vi.fn()} onOpenVaultAccess={vi.fn()} searchEnabled={searchEnabled} />,
  )
  fireEvent.click(screen.getByRole("button", { name: "Settings" }))
}

describe("SettingsMenu web search settings", () => {
  it.each([true, false])("shows the domain filter and instructions only with web search on (%s)", (searchEnabled) => {
    openMenu(searchEnabled)

    expect(screen.queryAllByText("Domain filter")).toHaveLength(searchEnabled ? 1 : 0)
    expect(screen.queryAllByText("System instructions")).toHaveLength(searchEnabled ? 1 : 0)
  })
})
