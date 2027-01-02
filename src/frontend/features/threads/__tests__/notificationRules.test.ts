// Tests which changes of a session are news, when news are sent, held or gathered, and how one notification words them.
import { describe, expect, it } from "vitest"
import type { ThreadStatus } from "@/lib/domain/threads"
import { GATHER_MS, isStillTrue, MAX_HOLD_MS, planNews, runNews, wordNews, type NewsKind, type SessionNews } from "../notificationRules"

const news = (threadId: string, kind: NewsKind, arrivedAtMs = 0): SessionNews => ({ threadId, kind, arrivedAtMs })
const sent = (pending: SessionNews[], nowMs: number, isTyping = false) => planNews(pending, nowMs, isTyping).due.map(({ threadId }) => threadId)

describe("runNews", () => {
  it.each<[string, ThreadStatus | undefined, ThreadStatus, boolean, NewsKind | null]>([
    ["a first look at a session", undefined, "waiting", false, null],
    ["no change", "running", "running", false, null],
    ["a new run", "idle", "running", false, null],
    ["a finished run", "running", "idle", false, "finished"],
    ["a question", "running", "waiting", false, "waiting"],
    ["a failed run", "running", "failed", false, "failed"],
    ["a failed run that settles", "failed", "idle", false, null],
    ["a run the user stopped", "running", "idle", true, null],
    ["a question the user stopped", "waiting", "idle", true, null],
    ["a failure of the user's own stop", "running", "failed", true, null],
  ])("tells %s", (_, before, status, isStoppedByUser, kind) => {
    expect(runNews(before, status, isStoppedByUser)).toBe(kind)
  })
})

describe("isStillTrue", () => {
  it.each<[NewsKind, ThreadStatus, boolean]>([
    ["waiting", "waiting", true], ["waiting", "running", false], ["failed", "failed", true], ["failed", "running", false],
    ["finished", "idle", true], ["finished", "running", false], ["merged", "idle", true], ["mergeFailed", "running", false],
  ])("%s of a session now %s: %s", (kind, status, holds) => {
    expect(isStillTrue(news("a", kind), status)).toBe(holds)
  })
})

describe("planNews", () => {
  it("gathers what comes shortly after the first and sends it at once, what needs the user first", () => {
    const pending = [news("done", "finished"), news("asks", "waiting", 1_000)]
    expect(planNews(pending, 1_000, false)).toEqual({ due: [], checkInMs: GATHER_MS - 1_000 })
    expect(sent(pending, GATHER_MS)).toEqual(["asks", "done"])
  })

  it.each<[NewsKind, boolean]>([["waiting", false], ["failed", false], ["mergeFailed", false], ["finished", true], ["merged", true]])(
    "while the user types, %s is held: %s", (kind, isHeld) => {
      expect(sent([news("a", kind)], GATHER_MS, true)).toEqual(isHeld ? [] : ["a"])
    })

  it("sends what typing held once the user pauses, and after the longest hold anyway", () => {
    const pending = [news("done", "finished")]
    expect(planNews(pending, GATHER_MS, true).checkInMs).toBeGreaterThan(0)
    expect(sent(pending, GATHER_MS + 1_000)).toEqual(["done"])
    expect(sent(pending, MAX_HOLD_MS - 1, true)).toEqual([])
    expect(sent(pending, MAX_HOLD_MS, true)).toEqual(["done"])
  })

  it("looks again for what it still holds after sending a question", () => {
    const { due, checkInMs } = planNews([news("done", "finished"), news("asks", "waiting")], GATHER_MS, true)
    expect(due.map(({ threadId }) => threadId)).toEqual(["asks"])
    expect(checkInMs).toBeGreaterThan(0)
  })

  it("rests without news", () => {
    expect(planNews([], 0, true)).toEqual({ due: [], checkInMs: null })
  })
})

describe("wordNews", () => {
  it.each<[NewsKind[], string, string]>([
    [["waiting"], "a", "Waiting for your answer"],
    [["finished", "merged"], "2 sessions are done", "a: Finished\nb: Merged"],
    [["waiting", "mergeFailed"], "2 sessions need you", "a: Waiting for your answer\nb: Merge failed"],
    [["failed", "finished", "finished"], "1 of 3 sessions needs you", "a: Run failed\nb: Finished\nc: Finished"],
  ])("words %j", (kinds, title, body) => {
    expect(wordNews(kinds.map((kind, index) => news("abc"[index], kind)), (threadId) => threadId)).toEqual({ title, body })
  })
})
