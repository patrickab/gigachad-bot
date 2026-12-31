import { expect, it } from "vitest"
import type { SessionDecision, SessionLogEntry } from "@/lib/domain/threads"
import { historyOf, newsOf } from "../sessionHistory"

const SEEN_AT = "2026-01-03T10:00:00Z"
const report = (status: string, topic: string, answeredAt: string | null = SEEN_AT): SessionLogEntry => ({ at: "2026-01-02T10:00:00Z", status, done: "- it", answeredAt, topic })
const decision = (code: string, topic: string, answeredAt: string | null): SessionDecision =>
  ({ code, question: "Ship it?", background: "", options: [], recommendation: "", about: "", askedAt: SEEN_AT, answer: "", answeredAt, topic })
const topic = (title: string) => ({ title, history: [`${title} so far`], updatedAt: SEEN_AT })

it("unseen reports are news, seen ones and answers stand behind their topic's lines", () => {
  const log = {
    entries: [report("Faster", "Speed", null), report("Slow", "Speed"), report("Restyled", "Looks")],
    decisions: [decision("D1", "Speed", SEEN_AT), decision("D2", "Speed", null)],
    topics: [topic("Speed"), topic("Looks")],
  }

  expect(newsOf(log).map(({ status }) => status)).toEqual(["Faster"])
  expect(historyOf(log).map(({ lines, reports, decisions }) => [lines, reports.map(({ status }) => status), decisions.map(({ code }) => code)])).toEqual([
    [["Speed so far"], ["Slow"], ["D1"]],
    [["Looks so far"], ["Restyled"], []],
  ])
})

it("a topic waits for the history until something of it was seen", () => {
  expect(historyOf({ entries: [report("New", "Speed", null)], decisions: [], topics: [topic("Speed")] })).toEqual([])
})

it("reports from before the topics come last, under no title", () => {
  const history = historyOf({ entries: [report("Shipped", "Speed"), report("Old", "")], decisions: [], topics: [topic("Speed")] })

  expect(history.map(({ title, reports }) => [title, reports.map(({ status }) => status)])).toEqual([["Speed", ["Shipped"]], ["", ["Old"]]])
})
