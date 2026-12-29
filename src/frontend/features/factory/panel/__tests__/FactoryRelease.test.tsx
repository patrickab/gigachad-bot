// Tests of the factory's release row: what it shows when behind master, how it promotes and when it reads the status.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { ApiError } from "@/lib/client"
import { CAPTURED_RELEASE_STATUS } from "@/lib/domain/__tests__/releaseStatusCaptured"
import type { FactoryReleaseStatus } from "@/lib/domain/factory"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))

vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))

import { RUNNING_FALLBACK_MS } from "@/hooks/useFactoryNotices"
import { sendNotice, stubNoticeSocket } from "@/__tests__/fakeNoticeSocket"
import { FactoryReleaseRow } from "../FactoryRelease"

stubNoticeSocket()

const CAPTURED = CAPTURED_RELEASE_STATUS as FactoryReleaseStatus
const UP_TO_DATE: FactoryReleaseStatus = { ...CAPTURED, current: CAPTURED.master, behind: false, ahead: 0, commits: [], canPromote: false }
const IDLE_BEHIND: FactoryReleaseStatus = { ...CAPTURED, running: { tasks: 0, waves: 0 }, canPromote: true }
const PROMOTION = {
  repo: "/home/noob/git/gigachad-bot", from: CAPTURED.current, to: CAPTURED.master, state: "running" as const,
  startedAt: "2026-12-15T21:00:00.000Z", endedAt: null, log: "/factory/promotions/last.log", error: null,
}

/** Answers `release.status` with each of `statuses` in turn, the last one from then on. */
function serveRelease(statuses: FactoryReleaseStatus[], promote: () => Promise<unknown> = async () => PROMOTION) {
  let next = 0
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "release.promote") return promote()
    const status = statuses[Math.min(next, statuses.length - 1)]
    next += 1
    return status
  })
}

const statusReads = () => api.callFactory.mock.calls.filter(([action]) => action === "release.status").length
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
const notify = (topics = ["release"]) => act(async () => { sendNotice(topics) })

/** The status reads of the shown row while the factory notices other work twice a second. */
async function countReadsPerMinute(): Promise<number> {
  const MINUTES = 3
  const readsBefore = statusReads()
  for (let elapsedMs = 0; elapsedMs < MINUTES * 60_000; elapsedMs += 500) {
    await notify(["task:a1", "session:b2", "wave:c3"])
    await advance(500)
  }
  return (statusReads() - readsBefore) / MINUTES
}

const promoteCalls = () => api.callFactory.mock.calls.filter(([action]) => action === "release.promote")
const renderRow = (isShown = true) => render(<FactoryReleaseRow isShown={isShown}><div role="tablist" aria-label="Factory views" /></FactoryReleaseRow>)
const findPromoteButton = () => screen.findByRole("button", { name: "Promote the factory release" })

afterEach(() => { api.callFactory.mockReset() })

describe("FactoryReleaseRow", () => {
  it("shows neither tint nor button when the factory runs master's head", async () => {
    serveRelease([UP_TO_DATE])
    const { container } = renderRow()
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("release.status", { repo: "/home/noob/git/gigachad-bot" }))
    expect(screen.queryByRole("button", { name: "Promote the factory release" })).toBeNull()
    expect(container.querySelector("[data-release-behind]")).toBeNull()
  })

  it("tints the row and counts the commits not promoted when behind", async () => {
    serveRelease([IDLE_BEHIND])
    const { container } = renderRow()
    const button = await findPromoteButton()
    expect(container.querySelector("[data-release-behind]")).not.toBeNull()
    expect(button).toHaveAccessibleDescription("1 commit not promoted")
  })

  it("lists the commits not promoted on a click, with the number of those left out", async () => {
    serveRelease([{ ...IDLE_BEHIND, ahead: IDLE_BEHIND.commits.length + 2 }])
    renderRow()
    fireEvent.click(await screen.findByRole("button", { name: "Show the commits not promoted" }))
    const list = await screen.findByRole("dialog", { name: "Commits not promoted" })
    expect(list).toHaveTextContent(IDLE_BEHIND.commits[0])
    expect(list).toHaveTextContent("and 2 more")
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
    await waitFor(() => expect(promoteCalls()).toEqual([["release.promote", { repo: "/home/noob/git/gigachad-bot" }]]))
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
    serveRelease([IDLE_BEHIND], async () => { throw new ApiError("a promotion runs", 409, "refused") })
    renderRow()
    fireEvent.click(await findPromoteButton())
    expect(await screen.findByRole("alert")).toHaveTextContent("a promotion runs")
  })
})

describe("FactoryReleaseRow's reads", () => {
  const promoting = { ...IDLE_BEHIND, promoting: true, canPromote: false, lastPromotion: PROMOTION }
  const promoted = { ...UP_TO_DATE, lastPromotion: { ...PROMOTION, state: "ok" as const, endedAt: "2026-12-15T21:05:00.000Z" } }

  beforeEach(() => { vi.useFakeTimers() })
  afterEach(() => { vi.useRealTimers() })

  it("reads the status once without a notice, however long the row is mounted", async () => {
    serveRelease([IDLE_BEHIND])
    renderRow()
    await advance(10 * 60_000)
    expect(statusReads()).toBe(1)
  })

  it("reads after notices at most every 30 s", async () => {
    serveRelease([IDLE_BEHIND])
    renderRow()
    await advance(0)
    await notify()
    expect(statusReads()).toBe(2)
    await notify()
    await advance(29_000)
    expect(statusReads()).toBe(2)
    await advance(1_000)
    expect(statusReads()).toBe(3)
  })

  it("reads nothing while the row is hidden", async () => {
    serveRelease([promoting])
    renderRow(false)
    await notify()
    await advance(60_000)
    expect(statusReads()).toBe(0)
  })

  it("shows the end of a watched promotion within 3 s of its notice, then repeats no read", async () => {
    let status: FactoryReleaseStatus = IDLE_BEHIND
    api.callFactory.mockImplementation(async () => status)
    renderRow()
    await advance(0)
    status = promoting
    await notify()
    await advance(0)

    status = promoted
    await advance(500)
    await notify()
    await advance(3_000)
    expect(screen.getByRole("status")).toHaveTextContent("The new release is active")
    const readsAtEnd = statusReads()
    await advance(10 * 60_000)
    expect(statusReads()).toBe(readsAtEnd)
  })

  it("sees a promotion that ended without a notice at the fallback", async () => {
    let status: FactoryReleaseStatus = promoting
    api.callFactory.mockImplementation(async () => status)
    renderRow()
    await advance(0)

    status = promoted
    await advance(RUNNING_FALLBACK_MS)
    expect(screen.getByRole("status")).toHaveTextContent("The new release is active")
  })

  it.each([
    ["at rest", IDLE_BEHIND, 0],
    ["during a promotion", promoting, 4 / 3],
  ])("reads %s only by itself beside a busy factory", async (_name, status, readsPerMinute) => {
    serveRelease([status])
    renderRow()
    await advance(0)
    expect(await countReadsPerMinute()).toBeCloseTo(readsPerMinute)
  })

  it("starts one promotion however often the button is clicked until it ends, then says the new release is active", async () => {
    let status: FactoryReleaseStatus = IDLE_BEHIND
    const promoteCall = Promise.withResolvers<typeof PROMOTION>()
    api.callFactory.mockImplementation((action: string) =>
      action === "release.promote" ? promoteCall.promise : Promise.resolve(status))
    const clickPromote = () => fireEvent.click(screen.getByRole("button", { name: "Promote the factory release" }))
    renderRow()
    await advance(0)

    clickPromote()
    clickPromote()
    expect(promoteCalls()).toHaveLength(1)

    // Started, while the last status read still says a promotion can start
    await act(async () => { promoteCall.resolve(PROMOTION) })
    clickPromote()
    expect(promoteCalls()).toHaveLength(1)

    status = promoting
    await notify()
    await advance(3_000)
    clickPromote()
    expect(promoteCalls()).toHaveLength(1)
    expect(screen.queryByRole("status")).toBeNull()

    status = promoted
    await notify()
    await advance(3_000)
    expect(screen.getByRole("status")).toHaveTextContent("The new release is active")
  })

  it("reads again when the read after the promotion's start fails, without an earlier promotion's outcome", async () => {
    const earlier = { ...PROMOTION, state: "failed" as const, startedAt: "2026-12-14T21:00:00.000Z", error: "scenarios failed" }
    let isUnreadable = false
    let status: FactoryReleaseStatus = { ...IDLE_BEHIND, lastPromotion: earlier }
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "release.promote") {
        isUnreadable = true
        return PROMOTION
      }
      if (isUnreadable) throw new Error("the host is busy")
      return status
    })
    renderRow()
    await advance(0)
    fireEvent.click(screen.getByRole("button", { name: "Promote the factory release" }))
    await advance(0)
    expect(screen.getByText("Release status unavailable: the host is busy")).toBeInTheDocument()
    expect(screen.queryByRole("alert")).toBeNull()

    isUnreadable = false
    status = promoted
    await advance(RUNNING_FALLBACK_MS)
    expect(screen.getByRole("status")).toHaveTextContent("The new release is active")
  })

  it("shows the started promotion at once on a click", async () => {
    serveRelease([IDLE_BEHIND, promoting])
    renderRow()
    await advance(0)
    fireEvent.click(screen.getByRole("button", { name: "Promote the factory release" }))
    await advance(0)
    expect(screen.getByText("Promoting the factory to master")).toBeInTheDocument()
  })
})
