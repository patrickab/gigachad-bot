// What a session's log becomes once it is read: a report is news until the user writes again or closes it, then its topic's few lines stand for it.
import type { SessionDecision, SessionLog, SessionLogEntry } from "@/lib/domain/threads"

export interface TopicHistory {
  /** Empty for what is from before the topics. */
  title: string
  lines: string[]
  updatedAt: string
  /** What the lines stand for, newest first. */
  reports: SessionLogEntry[]
  decisions: SessionDecision[]
}

/** The reports the user has not seen, newest first. */
export const newsOf = ({ entries }: Pick<SessionLog, "entries">): SessionLogEntry[] => entries.filter(({ answeredAt }) => !answeredAt)

export const openDecisionsOf = ({ decisions }: Pick<SessionLog, "decisions">): SessionDecision[] => decisions.filter(({ answeredAt }) => !answeredAt)

/** The topics with anything the user has seen, the last reported on first; what has no topic comes last, without lines. */
export function historyOf({ entries, decisions, topics }: SessionLog): TopicHistory[] {
  const seen = entries.filter(({ answeredAt }) => answeredAt)
  const answered = decisions.filter(({ answeredAt }) => answeredAt).sort((first, second) => Date.parse(second.answeredAt!) - Date.parse(first.answeredAt!))
  const titles = new Set(topics.map(({ title }) => title))
  const isOf = (title: string) => ({ topic }: { topic: string }) => titles.has(topic) ? topic === title : title === ""
  const untitled = { title: "", history: [], updatedAt: seen.at(-1)?.at ?? "" }
  return [...topics, untitled]
    .map(({ title, history, updatedAt }) => ({ title, lines: history, updatedAt, reports: seen.filter(isOf(title)), decisions: answered.filter(isOf(title)) }))
    .filter(({ reports, decisions }) => reports.length > 0 || decisions.length > 0)
}
