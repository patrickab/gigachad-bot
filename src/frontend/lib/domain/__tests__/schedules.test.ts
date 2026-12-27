import { describe, expect, it } from "vitest"
import { draftOf, newScheduleDraft, scheduleOf, wallTime, type Schedule } from "../schedules"

const NOW = Date.UTC(2030, 0, 7, 12)
const timezone = "America/New_York"

describe("schedule drafts", () => {
  it.each<[string, Schedule]>([
    ["daily", { cron: "5 8 * * *", biweekly: false, timezone }],
    ["weekdays", { cron: "0 17 * * 1-5", biweekly: false, timezone }],
    ["weekly", { cron: "30 9 * * 0", biweekly: false, timezone }],
    ["biweekly", { cron: "30 9 * * 0", biweekly: true, timezone }],
    ["monthly", { cron: "0 8 1 * *", biweekly: false, timezone }],
    ["monthly", { cron: "15 9 28 * *", biweekly: false, timezone }],
    ["cron", { cron: "0 8 31 * *", biweekly: false, timezone }],
    ["cron", { cron: "0 9 3,17 * *", biweekly: false, timezone }],
    ["cron", { cron: "0 8,12 * * *", biweekly: false, timezone }],
    ["interval", { everyMinutes: 90, biweekly: false, timezone }],
    ["interval", { everyMinutes: 2 * 24 * 60, biweekly: false, timezone }],
  ])("shows a schedule as %s and gives it back unchanged", (frequency, schedule) => {
    const draft = draftOf(schedule, NOW)
    expect(draft.frequency).toBe(frequency)
    expect(scheduleOf(draft)).toEqual(schedule)
  })

  it("shows a single time on the clocks of its timezone", () => {
    const draft = draftOf({ runAt: "2030-07-01T12:00:00Z", biweekly: false, timezone }, NOW)
    expect(scheduleOf(draft)).toEqual({ runAt: "2030-07-01T08:00", biweekly: false, timezone })
    expect(wallTime("2030-07-01T04:00:00Z", timezone)).toBe("2030-07-01T00:00")
  })

  it("has no schedule while a field is empty or no whole number of minutes", () => {
    const draft = newScheduleDraft(NOW)
    expect(scheduleOf({ ...draft, time: "" })).toBeNull()
    expect(scheduleOf({ ...draft, frequency: "interval", every: "" })).toBeNull()
    expect(scheduleOf({ ...draft, frequency: "interval", every: "0.001" })).toBeNull()
  })
})
