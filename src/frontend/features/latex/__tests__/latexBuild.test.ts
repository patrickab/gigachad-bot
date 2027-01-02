// LaTeX builds and other queued jobs: one at a time, with one follow-up for changes meanwhile.
// @vitest-environment node
import { describe, expect, it, vi } from "vitest"
import { readOneAtATime } from "@/lib/domain/readOneAtATime"

describe("readOneAtATime", () => {
  it("runs one follow-up for any number of triggers during a build", async () => {
    const builds: Array<PromiseWithResolvers<void>> = []
    const trigger = readOneAtATime(() => {
      const build = Promise.withResolvers<void>()
      builds.push(build)
      return build.promise
    })

    void trigger()
    expect(builds).toHaveLength(1)
    void trigger()
    void trigger()
    const last = trigger()
    expect(builds).toHaveLength(1)

    builds[0].resolve()
    await vi.waitFor(() => expect(builds).toHaveLength(2))
    builds[1].resolve()
    await last
    expect(builds).toHaveLength(2)
  })

  it("starts a fresh build once idle", async () => {
    let started = 0
    const trigger = readOneAtATime(async () => { started++ })
    await trigger()
    await trigger()
    expect(started).toBe(2)
  })

  it("does not overlap the follow-up when asked again as a build ends", async () => {
    let running = 0
    let mostRunning = 0
    const trigger = readOneAtATime(async () => {
      mostRunning = Math.max(mostRunning, ++running)
      await new Promise((resolve) => setTimeout(resolve))
      running--
    })

    const asAFirstBuildEnds = trigger().then(() => trigger())
    await Promise.all([trigger(), asAFirstBuildEnds])
    expect(mostRunning).toBe(1)
  })
})
