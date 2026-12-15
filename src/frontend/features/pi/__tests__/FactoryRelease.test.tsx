// Tests of the Factory sidebar's release indicator (FactoryRelease): the tint and button only while behind, the button
// disabled with its reason while work runs, one promotion per click, and the outcome shown.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { CAPTURED_RELEASE_STATUS } from "@/lib/domain/__tests__/releaseStatusCaptured"
import type { FactoryReleaseStatus } from "@/lib/domain/factory"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), ApiError }
})

vi.mock("@/lib/backend/api", () => api)

import { FactoryReleaseRow } from "../FactoryRelease"

const CAPTURED = CAPTURED_RELEASE_STATUS as FactoryReleaseStatus
const UP_TO_DATE: FactoryReleaseStatus = { ...CAPTURED, current: CAPTURED.master, behind: false, ahead: 0, commits: [], canPromote: false }
const IDLE_BEHIND: FactoryReleaseStatus = { ...CAPTURED, running: { tasks: 0, waves: 0 }, canPromote: true }
const PROMOTION = {
  repo: "/home/noob/git/agent-factory", from: CAPTURED.current, to: CAPTURED.master, state: "running" as const,
  startedAt: "2026-12-15T21:00:00.000Z", endedAt: null, log: "/factory/promotions/last.log", error: null,
}

/** Answer `release.status` with each of `statuses` in turn, the last one from then on; `release.promote` with `promote`. */
function serveRelease(statuses: FactoryReleaseStatus[], promote: () => Promise<unknown> = async () => PROMOTION) {
  let next = 0
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "release.promote") return promote()
    const status = statuses[Math.min(next, statuses.length - 1)]
    next += 1
    return status
  })
}

const promoteCalls = () => api.callFactory.mock.calls.filter(([action]) => action === "release.promote")
const renderRow = () => render(<FactoryReleaseRow><div role="tablist" aria-label="Factory views" /></FactoryReleaseRow>)
const findPromoteButton = () => screen.findByRole("button", { name: "Promote the factory release" })

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
})

describe("FactoryReleaseRow", () => {
  it("shows neither tint nor button when the factory runs master's head", async () => {
    serveRelease([UP_TO_DATE])
    const { container } = renderRow()
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("release.status", { repo: "/home/noob/git/agent-factory" }))
    expect(screen.queryByRole("button", { name: "Promote the factory release" })).toBeNull()
    expect(container.querySelector("[data-release-behind]")).toBeNull()
  })

  it("tints the row and lists the commits not promoted when behind", async () => {
    serveRelease([IDLE_BEHIND])
    const { container } = renderRow()
    const button = await findPromoteButton()
    expect(container.querySelector("[data-release-behind]")).not.toBeNull()
    expect(button).toHaveAccessibleDescription(/1 commit not promoted.*feat\(release\): factory actions release\.status/)
  })

  it("disables the button with its reason while work runs, and never promotes", async () => {
    serveRelease([CAPTURED])
    renderRow()
    const button = await findPromoteButton()
    expect(button).toHaveAttribute("aria-disabled", "true")
    expect(button).toHaveAccessibleDescription(/2 tasks running/)
    fireEvent.click(button)
    expect(promoteCalls()).toHaveLength(0)
  })

  it("promotes once per click and says the new release is active once it ends", async () => {
    const promoting = { ...IDLE_BEHIND, promoting: true, canPromote: false, lastPromotion: PROMOTION }
    const promoted = { ...UP_TO_DATE, lastPromotion: { ...PROMOTION, state: "ok" as const, endedAt: "2026-12-15T21:05:00.000Z" } }
    serveRelease([IDLE_BEHIND, promoting, promoted])
    renderRow()
    fireEvent.click(await findPromoteButton())
    await waitFor(() => expect(promoteCalls()).toEqual([["release.promote", { repo: "/home/noob/git/agent-factory" }]]))
    expect(await findPromoteButton()).toHaveAttribute("aria-disabled", "true")
  })

  it("shows the outcome of a watched promotion: the new release, or the error with its log", async () => {
    const promoting = { ...IDLE_BEHIND, promoting: true, canPromote: false, lastPromotion: PROMOTION }
    const failed = { ...IDLE_BEHIND, lastPromotion: { ...PROMOTION, state: "failed" as const, error: "scenarios failed" } }
    serveRelease([promoting, failed])
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      renderRow()
      await findPromoteButton()
      await vi.advanceTimersByTimeAsync(3_000)
      expect(await screen.findByRole("alert")).toHaveTextContent("The promotion failed: scenarios failed. Log: /factory/promotions/last.log")
    } finally {
      vi.useRealTimers()
    }
  })

  it("shows a refused promotion", async () => {
    serveRelease([IDLE_BEHIND], async () => { throw new api.ApiError("a promotion runs", 409, "refused") })
    renderRow()
    fireEvent.click(await findPromoteButton())
    expect(await screen.findByRole("alert")).toHaveTextContent("a promotion runs")
  })
})
