import { expect, it } from "vitest"
import type { SessionDecision, SessionLogEntry } from "@/lib/domain/threads"
import { handledBetween, historyOf, newsOf } from "../sessionHistory"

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

it("what was handled belongs to the landing it led to, and only the rest is current", () => {
  const at = (day: number) => `2026-01-0${day}T10:00:00Z`
  const log = {
    entries: [6, 4, 3, 1].map((day) => ({ ...report(`Day ${day}`, "Speed"), at: at(day) })).concat({ ...report("Unseen", "Speed", null), at: at(2) }),
    decisions: [decision("D1", "Speed", at(2)), decision("D2", "Speed", at(5)), decision("D3", "Speed", null)],
    topics: [topic("Speed")],
  }
  const names = ({ reports, decisions }: ReturnType<typeof handledBetween>) => [...reports.map(({ status }) => status), ...decisions.map(({ code }) => code)]

  expect(names(handledBetween(log, undefined, at(2)))).toEqual(["Day 1", "D1"])
  expect(names(handledBetween(log, at(2), at(4)))).toEqual(["Day 4", "Day 3"])
  expect(historyOf(log, at(4)).map(names)).toEqual([["Day 6", "D2"]])
})
