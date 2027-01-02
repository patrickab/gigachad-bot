// The shared state of threads' work against a faked network.
// @vitest-environment node
import { afterEach, describe, expect, it, vi } from "vitest"
import { holdsUnmergedWork } from "../threadWorkspace"

afterEach(() => vi.unstubAllGlobals())

describe("holdsUnmergedWork", () => {
  it("asks the backend about that thread only", async () => {
    const askedThreadIds: string[][] = []
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      askedThreadIds.push(new URL(String(input)).searchParams.getAll("threadId"))
      return Response.json(["t1"])
    }))

    expect(await holdsUnmergedWork("t1")).toBe(true)

    expect(askedThreadIds).toEqual([["t1"]])
  })
})
