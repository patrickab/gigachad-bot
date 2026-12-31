// Tests what the reads of the repo map make of the explorer's answers.
import { afterEach, expect, it, vi } from "vitest"
import { readRepoMapGraph } from "../api/repoMap"

const answerWith = (body: string | null, init: ResponseInit) => vi.stubGlobal("fetch", vi.fn(async () => new Response(body, init)))

afterEach(() => { vi.unstubAllGlobals() })

it("answers null for a graph that still has the held revision", async () => {
  answerWith(null, { status: 304 })
  expect(await readRepoMapGraph("repo", "r1")).toBeNull()
})

it("passes on why the explorer refused, which it says in plain text", async () => {
  answerWith("No repository is named repo.", { status: 404, headers: { "Content-Type": "text/plain" } })
  await expect(readRepoMapGraph("repo", null)).rejects.toMatchObject({ message: "No repository is named repo.", status: 404 })
})
