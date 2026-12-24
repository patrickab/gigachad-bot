// The changelog tab: the factory's markdown, its empty state and a failed read tried again.
import { beforeEach, expect, it, vi } from "vitest"
import { fireEvent, render, screen } from "@testing-library/react"
import { ChangelogView } from "../ChangelogView"

const callFactory = vi.hoisted(() => vi.fn())
vi.mock("@/lib/client", async (original) => ({ ...await original<object>(), callFactory }))

beforeEach(() => callFactory.mockReset())

it("shows the repository's changelog as markdown", async () => {
  callFactory.mockResolvedValue({ repo: "/repo", markdown: "# 2026-12-23\n\n## feat: a button\n\n- You can press it" })
  render(<ChangelogView repo="/repo" />)
  expect(await screen.findByRole("heading", { level: 2, name: "feat: a button" })).toBeInTheDocument()
  expect(callFactory).toHaveBeenCalledWith("repos.changelog", { repo: "/repo" })
})

it("says when no merge is recorded, after a failed read was tried again", async () => {
  callFactory.mockRejectedValueOnce(new Error("no git repository")).mockResolvedValue({ repo: "/repo", markdown: "" })
  render(<ChangelogView repo="/repo" />)
  expect(await screen.findByRole("alert")).toHaveTextContent("no git repository")
  fireEvent.click(screen.getByRole("button", { name: "Retry" }))
  expect(await screen.findByText(/No merges recorded yet/)).toBeInTheDocument()
})
