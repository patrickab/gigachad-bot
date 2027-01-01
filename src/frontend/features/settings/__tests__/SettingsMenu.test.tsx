// The settings menu: web search settings only while that tool is enabled, and the sidebar tools it opens.
import { fireEvent, render, screen } from "@testing-library/react"
import { Blocks } from "lucide-react"
import { describe, expect, it, vi } from "vitest"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { SettingsMenu } from "@/features/settings/SettingsMenu"

const host = vi.hoisted(() => ({ hasAccess: false }))
vi.mock("@/contexts/SettingsContext", async (original) => ({ ...await original<typeof import("@/contexts/SettingsContext")>(), useHostAccess: () => host.hasAccess }))

const defineTool = (name: string, scope: "settings" | "project") =>
  defineSnapView({ kind: name, noun: name, icon: Blocks, useTitle: () => name, showsFile: false, sidebarTool: { order: 1, scope } })
defineTool("notes", "settings")
defineTool("plans", "project")

function openMenu(searchEnabled: boolean) {
  render(
    <SettingsMenu prompts={{}} config={DEFAULT_TAB_CONFIG} onConfigChange={vi.fn()} onEditPrompts={vi.fn()} onOpenStore={vi.fn()} onOpenMachines={vi.fn()} onOpenVaultAccess={vi.fn()} searchEnabled={searchEnabled} />,
  )
  fireEvent.click(screen.getByRole("button", { name: "Settings" }))
  fireEvent.click(screen.getByRole("button", { name: "More settings" }))
}

describe("SettingsMenu web search settings", () => {
  it.each([true, false])("shows the domain filter and instructions only with web search on (%s)", (searchEnabled) => {
    openMenu(searchEnabled)

    expect(screen.queryAllByText("Domain filter")).toHaveLength(searchEnabled ? 1 : 0)
    expect(screen.queryAllByText("System instructions")).toHaveLength(searchEnabled ? 1 : 0)
  })
})

describe("SettingsMenu sidebar tools", () => {
  const toolRow = (name: RegExp) => screen.queryByRole("button", { name })

  it("opens its own tools in the sidebar and lists no project's", () => {
    host.hasAccess = true
    openMenu(false)
    expect(toolRow(/plans/i)).toBeNull()
    fireEvent.click(toolRow(/notes/i)!)
    expect(openViews.get()).toMatchObject([{ kind: "notes", dockedIn: SIDEBAR_DOCK }])
  })

  it("lists none without host access", () => {
    host.hasAccess = false
    openMenu(false)
    expect(toolRow(/notes|plans/i)).toBeNull()
  })
})
