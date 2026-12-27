// Scheduled tasks as their form shows them: the choices of a person ("Weekdays at 08:00") to and from the backend's
// `Schedule` (`src/lib/threads/scheduled_tasks.py`), which holds a cron expression, an interval or a single time.
// - Times are wall times of the schedule's timezone, not of this browser
import type { components } from "@/lib/client/generated/openapi"

type Schemas = components["schemas"]
export type ScheduledTask = Schemas["ScheduledTask"]
export type TaskDefinition = Schemas["TaskDefinition"]
export type TaskRun = Schemas["TaskRun"]
export type Schedule = Schemas["Schedule"]

export type Frequency = "once" | "interval" | "daily" | "weekdays" | "weekly" | "biweekly" | "monthly" | "cron"

/** What the form holds; only the fields of its `frequency` count. */
export interface ScheduleDraft {
  frequency: Frequency
  /** `YYYY-MM-DDTHH:mm`, as a `datetime-local` input takes it. */
  runAt: string
  every: string
  unit: "minutes" | "hours" | "days"
  /** `HH:mm`. */
  time: string
  /** Cron's day of the week, 0 for Sunday. */
  weekday: string
  /** Day of the month, one of `MONTH_DAYS`. */
  monthDay: string
  cron: string
  timezone: string
}

const MINUTES_PER_UNIT = { minutes: 1, hours: 60, days: 24 * 60 } as const
const MS_PER_HOUR = 3_600_000
/** `m h * * *`, on weekdays or on one day of the week. */
const CLOCK_CRON = /^(\d{1,2}) (\d{1,2}) \* \* (\*|1-5|[0-6])$/

/** `m h d * *`, on one day of every month. */
const MONTH_CRON = /^(\d{1,2}) (\d{1,2}) ([1-9]|1\d|2[0-8]) \* \*$/
/** The days every month has: cron skips the months without a 29th, 30th or 31st. */
export const MONTH_DAYS = Array.from({ length: 28 }, (_, index) => String(index + 1))

const clockTime = (hour: string, minute: string) => `${hour.padStart(2, "0")}:${minute.padStart(2, "0")}`

export const browserTimezone = (): string => Intl.DateTimeFormat().resolvedOptions().timeZone

/** The time `iso` as `YYYY-MM-DDTHH:mm` on the clocks of `timezone`. */
export function wallTime(iso: string | number, timezone: string): string {
  return new Date(iso).toLocaleString("sv-SE", { timeZone: timezone, dateStyle: "short", timeStyle: "short" }).replace(" ", "T")
}

export function newScheduleDraft(now: number): ScheduleDraft {
  const timezone = browserTimezone()
  const nextHour = Math.ceil((now + 1) / MS_PER_HOUR) * MS_PER_HOUR
  return { frequency: "daily", runAt: wallTime(nextHour, timezone), every: "1", unit: "hours", time: "08:00", weekday: "1", monthDay: "1", cron: "0 8 * * *", timezone }
}

export function draftOf(schedule: Schedule, now: number): ScheduleDraft {
  const draft = { ...newScheduleDraft(now), timezone: schedule.timezone }
  if (schedule.runAt) return { ...draft, frequency: "once", runAt: wallTime(schedule.runAt, schedule.timezone) }
  if (schedule.everyMinutes) {
    const minutes = schedule.everyMinutes
    const unit = (["days", "hours"] as const).find((candidate) => minutes % MINUTES_PER_UNIT[candidate] === 0) ?? "minutes"
    return { ...draft, frequency: "interval", every: String(minutes / MINUTES_PER_UNIT[unit]), unit }
  }
  const cron = schedule.cron ?? ""
  const month = MONTH_CRON.exec(cron)
  if (month) return { ...draft, frequency: "monthly", time: clockTime(month[2], month[1]), monthDay: month[3], cron }
  const clock = CLOCK_CRON.exec(cron)
  if (!clock) return { ...draft, frequency: "cron", cron }
  const [, minute, hour, day] = clock
  const time = clockTime(hour, minute)
  if (day === "*") return { ...draft, frequency: "daily", time, cron }
  if (day === "1-5") return { ...draft, frequency: "weekdays", time, cron }
  return { ...draft, frequency: schedule.biweekly ? "biweekly" : "weekly", time, weekday: day, cron }
}

/** The schedule a draft stands for, null while a field it needs is empty. */
export function scheduleOf(draft: ScheduleDraft): Schedule | null {
  const common = { biweekly: draft.frequency === "biweekly", timezone: draft.timezone }
  if (draft.frequency === "once") return draft.runAt ? { runAt: draft.runAt, ...common } : null
  if (draft.frequency === "interval") {
    const everyMinutes = Number(draft.every) * MINUTES_PER_UNIT[draft.unit]
    return Number.isInteger(everyMinutes) && everyMinutes > 0 ? { everyMinutes, ...common } : null
  }
  if (draft.frequency === "cron") return draft.cron.trim() ? { cron: draft.cron.trim(), ...common } : null
  if (!draft.time) return null
  const [hour, minute] = draft.time.split(":").map(Number)
  if (draft.frequency === "monthly") return { cron: `${minute} ${hour} ${draft.monthDay} * *`, ...common }
  const day = { daily: "*", weekdays: "1-5", weekly: draft.weekday, biweekly: draft.weekday }[draft.frequency]
  return { cron: `${minute} ${hour} * * ${day}`, ...common }
}

/** `Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks. */
export function dayAndTime(iso: string, now: number): string {
  const date = new Date(iso)
  const time = date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })
  const midnight = (ms: number) => new Date(ms).setHours(0, 0, 0, 0)
  const days = Math.round((midnight(date.getTime()) - midnight(now)) / (24 * MS_PER_HOUR))
  const near = { [-1]: "Yesterday", 0: "Today", 1: "Tomorrow" }[days]
  if (near) return `${near} ${time}`
  if (days > 1 && days < 7) return `${date.toLocaleDateString("en-GB", { weekday: "short" })} ${time}`
  const isThisYear = date.getFullYear() === new Date(now).getFullYear()
  return `${date.toLocaleDateString("en-GB", { day: "numeric", month: "short", ...(!isThisYear && { year: "numeric" }) })} ${time}`
}
