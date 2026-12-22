import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { SettingsProvider, useHostAccess, useSettings } from "../SettingsContext"

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchBackendConfig: vi.fn(async () => ({
    vision_model: "vision",
    neovim_available: false,
    learnharness_url: null,
    host_access: true,
  })),
  fetchUserSettings: vi.fn(async () => ({ last_model: "last-used" })),
}))

function Probe() {
  const hostAccess = useHostAccess()
  const { tabDefaults } = useSettings()
  return <output>{`${tabDefaults.selectedModel || "none"} ${hostAccess ? "host" : "guest"}`}</output>
}

describe("SettingsProvider", () => {
  it("derives the tab model from the most recently used model and host access from the backend config", async () => {
    render(<SettingsProvider><Probe /></SettingsProvider>)
    expect(screen.getByRole("status")).toHaveTextContent("none guest")
    expect(await screen.findByText("last-used host")).toBeInTheDocument()
  })
})
