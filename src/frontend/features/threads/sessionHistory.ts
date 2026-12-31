// What a session's log becomes once it is read: a report is news until the user writes again or closes it, then its topic's few lines stand for it.
import type { Briefing, SessionDecision, SessionLog, SessionLogEntry } from "@/lib/domain/threads"

/** What the user has seen and answered of a log, newest first. */
export interface Handled {
  reports: SessionLogEntry[]
  decisions: SessionDecision[]
}

export interface TopicHistory extends Handled {
  /** Empty for what is from before the topics. */
  title: string
  lines: string[]
  updatedAt: string
}

/** The reports the user has not seen, newest first. */
export const newsOf = ({ entries }: Pick<SessionLog, "entries">): SessionLogEntry[] => entries.filter(({ answeredAt }) => !answeredAt)

export const openDecisionsOf = ({ decisions }: Pick<SessionLog, "decisions">): SessionDecision[] => decisions.filter(({ answeredAt }) => !answeredAt)

/** Whether the session has news or an open decision for the user. */
export const isWaiting = (briefing: Briefing | undefined): boolean => briefing !== undefined && (!briefing.answeredAt || briefing.openDecisions > 0)

/** What was handled after `after`, a landing, and up to `until`, the next one. Without `after` from the start on, without `until` up to now. */
export function handledBetween({ entries, decisions }: Pick<SessionLog, "entries" | "decisions">, after?: string, until?: string): Handled {
  const isWithin = (at: string) => (!after || Date.parse(at) > Date.parse(after)) && (!until || Date.parse(at) <= Date.parse(until))
  return {
    reports: entries.filter(({ at, answeredAt }) => answeredAt && isWithin(at)),
    decisions: decisions.filter(({ answeredAt }) => answeredAt && isWithin(answeredAt))
      .sort((first, second) => Date.parse(second.answeredAt!) - Date.parse(first.answeredAt!)),
  }
}

/** The topics with anything the user has seen since the landing at `landedAt`, the last reported on first; what has no topic comes last, without lines. */
export function historyOf(log: SessionLog, landedAt?: string): TopicHistory[] {
  const { topics } = log
  const { reports: seen, decisions: answered } = handledBetween(log, landedAt)
  const titles = new Set(topics.map(({ title }) => title))
  const isOf = (title: string) => ({ topic }: { topic: string }) => titles.has(topic) ? topic === title : title === ""
  const untitled = { title: "", history: [], updatedAt: seen.at(-1)?.at ?? "" }
  return [...topics, untitled]
    .map(({ title, history, updatedAt }) => ({ title, lines: history, updatedAt, reports: seen.filter(isOf(title)), decisions: answered.filter(isOf(title)) }))
    .filter(({ reports, decisions }) => reports.length > 0 || decisions.length > 0)
}
